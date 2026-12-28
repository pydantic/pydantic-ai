"""Incremental Markdown rendering for native Pydantic AI events."""

import io
import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from functools import partial
from typing import IO

import anyio
from rich.cells import cell_len
from rich.console import Console, Group, RenderableType
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text
from termflow import Parser, Renderer
from termflow.ansi import UNDERLINE_OFF, UNDERLINE_ON, fg_color, make_link
from termflow.parser.events import (
    BlockquoteEndEvent,
    CodeBlockEndEvent,
    CodeBlockLineEvent,
    CodeBlockStartEvent,
    EmptyLineEvent,
    HeadingEvent,
    ListEndEvent,
    ListItemEndEvent,
    ParseEvent,
    TableEndEvent,
)
from termflow.parser.inline import CODE_SPAN_RE, IMAGE_RE, LINK_RE
from termflow.render.heading import _heading_codes  # pyright: ignore[reportPrivateUsage]
from termflow.render.style import RenderFeatures, RenderStyle
from termflow.stream import SmoothWriter
from termflow.syntax import LANGUAGE_ALIASES

from pydantic_ai import (
    AgentStreamEvent,
    CapabilityEvent,
    CompactionEndEvent,
    CompactionPart,
    CompactionStartEvent,
    EnqueuedMessagesEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)
from pydantic_ai_harness.background_tools import BackgroundToolResultPart
from pydantic_ai_harness.peers import PeerMessagePart
from pydantic_ai_harness.sub_agents import TaskOutputPart
from pydantic_ai_pax.config import ToolCallDisplay
from pydantic_ai_pax.runtime.sandbox_calls import DelegationToolCallEvent, SandboxCallOrder
from pydantic_ai_pax.ui.prompt.code_pan import CODE
from pydantic_ai_pax.ui.prompt.prompt_selection import trim_url
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import DROP, PREVIEW, MarkdownBlock
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.compaction import (
    CompactionNotice,
    compaction_end_label,
    compaction_part_label,
    compaction_start_label,
    compaction_summary,
    is_effective_compaction,
)
from pydantic_ai_pax.ui.rendering.explored_group import ExploredGroup
from pydantic_ai_pax.ui.rendering.grep_output import GrepOutput
from pydantic_ai_pax.ui.rendering.markdown_table import table_lines
from pydantic_ai_pax.ui.rendering.native_tool_calls import native_stream_event
from pydantic_ai_pax.ui.rendering.task_failures import print_row
from pydantic_ai_pax.ui.rendering.task_reports import TaskReports
from pydantic_ai_pax.ui.rendering.tool_group import ToolCallGroup
from pydantic_ai_pax.ui.rendering.tool_output import (
    PROSE,
    BackgroundCompletionInfo,
    BackgroundCompletionLookup,
    ColorSystemName,
    ToolOutput,
    color_system,
    one_line,
    render_to_ansi,
    terminal_text,
    tool_arguments_text,
)

PROMPT_MARKER = '> '
"""What starts an echoed prompt; its wrapped rows are indented by its width."""


def prompt_line(text: str) -> Text:
    """Text the user typed, as the transcript shows it.

    An accent marker and bold text set it apart from answers, on a tinted background under a palette or
    under `default` when the terminal reported its background.
    """
    background = theme.prompt_background()
    on = '' if background is None else f' on {background}'
    return Text.assemble(
        (PROMPT_MARKER, theme.color(theme.ACCENT) + on), (terminal_text(text, keep=PROSE), 'bold' + on)
    )


def peer_message_row(part: PeerMessagePart) -> Group:
    """A delivered peer message as one muted row naming its sender; a `Group` keeps `print` from wrapping it."""
    row = f'message from {one_line(part.sender)}: {one_line(part.message.text)}'
    return Group(Text(row, style=theme.color(theme.MUTED), no_wrap=True, overflow='ellipsis'))


def print_prompt(console: Console, text: str) -> None:
    """Echo a submitted prompt, wrapped rows indented under its first, then a blank line.

    In the live prompt the prompt is its own transcript item, so a new width or theme wraps it again.
    """
    surface = console.file
    if console.is_terminal and isinstance(surface, PromptSurface):
        render = partial(_prompt_ansi, colors=color_system(console))
        block = surface.markdown(render=render, width=console.width)
        # Rows first: a repaint between the two calls would otherwise count an empty prompt as shown.
        block.write(render(source=text, width=console.width))
        block.extend(text)
    else:
        _print_prompt_rows(console, text)
    console.print()


def _prompt_ansi(*, source: str, width: int, colors: ColorSystemName | None) -> str:
    """The prompt's rows at `width`; `colors` must be the stream console's colour system, see `render_markdown`."""
    return render_to_ansi(lambda console: _print_prompt_rows(console, source), width=width, colors=colors)


def _print_prompt_rows(console: Console, text: str) -> None:
    marker, body = prompt_line(text).divide([len(PROMPT_MARKER)])
    indent = Text(' ' * marker.cell_len, style=Style(bgcolor=theme.prompt_background()))
    for index, row in enumerate(body.wrap(console, max(console.width - marker.cell_len, 1))):
        row.rstrip()
        console.print((marker if index == 0 else indent) + row, highlight=False, no_wrap=True)


def markdown_style() -> RenderStyle:
    """Keep the existing Markdown colours, readable on a light terminal, unless a Termflow palette is selected."""
    palette = theme.current()
    if palette is not None:
        return palette.to_render_style()
    return RenderStyle(
        bright=theme.color(theme.LITHIUM),
        head=theme.color(theme.PURPLE),
        symbol=theme.color(theme.CALCIUM),
        grey=theme.color(theme.GREY),
        dark=theme.DARK_PURPLE,
        mid=theme.ELEMENT_PURPLE,
        light=theme.color(theme.GREY),
        link=theme.color(theme.AQUA),
        error=theme.color(theme.CALCIUM),
    )


MAX_LINK = 2048
"""The longest URL Pax makes a terminal hyperlink, since the escape repeats it: per streamed chunk, or per folded row."""
_BARE_URL = r'(?<![\w/])https?://[^\s<>`]+'
_BARE_URL_RE = re.compile(_BARE_URL)
_URL_RE = re.compile(rf'<(https?://[^\s<>]+)>|{_BARE_URL}')


def linkify_text(text: str) -> Text:
    """Plain `text` whose bare URLs are terminal hyperlinks, left unlinked if not printable or over `MAX_LINK`."""
    result = Text()
    pos = 0
    for match in _BARE_URL_RE.finditer(text):
        url = trim_url(match[0])
        result.append(text[pos : match.start()])
        result.append(url, style=Style(link=url) if url.isprintable() and len(url) <= MAX_LINK else None)
        pos = match.start() + len(url)
    result.append(text[pos:])
    return result


_URL_START, _URL_END = '\ufdd0', '\ufdd1'
"""Marks around a URL while Termflow formats the line.

Model text cannot forge them: `terminal_text` escapes these noncharacters, and the
HTML entity decoding Termflow applies turns `&#xFDD0;` into nothing.
"""
_MARKED_URL_RE = re.compile(f'{_URL_START}([^{_URL_END}]*){_URL_END}')


_CODE_SPAN_SGR_RE = re.compile(r'\x1b\[2m([^\x1b]*)\x1b\[22m')
"""Termflow's inline code: dim on, the code, dim off (which is also bold off, so only this pair is matched)."""


class MarkdownRenderer(Renderer):
    """Termflow's renderer, also highlighting bare `https://` and `<https://...>` URLs as links."""

    _enclosing = ''
    """Codes that restore the style a link or code span interrupts, for headings Termflow styles around the text."""

    def render(self, event: ParseEvent) -> None:
        """Render one event, remembering a heading's style for links inside it."""
        self._enclosing = _heading_codes(event.level, self.style)[0] if isinstance(event, HeadingEvent) else ''
        # Termflow buffers a table's header, rows and alignments until its end event and draws it
        # there only once the table started and its header is set (`Renderer.render`); pax draws it
        # instead, then clears the header so the base class only resets its table state.
        if isinstance(event, TableEndEvent) and self._table_started and self._table_header is not None:
            for line in table_lines(
                header=[self._format_inline(cell) for cell in self._table_header],
                rows=[[self._format_inline(cell) for cell in row] for row in self._table_rows],
                alignments=self._table_alignments,
                width=self._current_width(),
                margin=self._margin(),
                style=self.style,
            ):
                self._writeln(line)
            self._table_header = None
        super().render(event)

    def _format_inline(self, text: str) -> str:
        # Code and link targets show joiners and marks as escapes, as a command does, so what is copied or opened
        # has no hidden characters; a link's label is prose.
        text = CODE_SPAN_RE.sub(lambda code: terminal_text(code[0]), text)
        text = LINK_RE.sub(lambda link: f'[{link[1]}]({terminal_text(link[2])})', text)
        text = _URL_RE.sub(lambda url: terminal_text(url[0]), text)
        # Each pattern's matches are disjoint, so marking them is linear in the line length.
        taken = bytearray(len(text))
        for pattern in (CODE_SPAN_RE, IMAGE_RE, LINK_RE):
            for match in pattern.finditer(text):
                taken[match.start() : match.end()] = b'\x01' * (match.end() - match.start())

        def mark(match: re.Match[str]) -> str:
            if taken[match.start()]:
                return match[0]
            url = match[1] or trim_url(match[0])
            rest = '' if match[1] else match[0][len(url) :]
            return f'{_URL_START}{url}{_URL_END}{rest}'

        formatted = _MARKED_URL_RE.sub(self._link, super()._format_inline(_URL_RE.sub(mark, text)))
        if theme.current() is None and theme.light_background() is not None:
            # Termflow dims inline code, which leaves black text near 3:1 on white; paint it muted instead,
            # then restore a heading's colour, as after a link.
            muted = theme.sgr(theme.MUTED)
            formatted = _CODE_SPAN_SGR_RE.sub(lambda code: f'{muted}{code[1]}\x1b[39m{self._enclosing}', formatted)
        return formatted

    def _link(self, match: re.Match[str]) -> str:
        url = match[1]
        if '\x1b' in url:  # Other formatting split the URL; leave it as Termflow styled it.
            return url
        # Reset only the foreground so surrounding bold and thinking dim continue after the link.
        label = f'{fg_color(self.style.link)}{url}\x1b[39m'
        linked = self.features.hyperlinks and len(url) <= MAX_LINK
        link = make_link(url, label) if linked else f'{UNDERLINE_ON}{label}{UNDERLINE_OFF}'
        return link + self._enclosing


class LinkOutput(io.StringIO):
    """Scope streamed hyperlinks to each write so editor paints and aborts stay unlinked."""

    def __init__(self, *, output: IO[str]) -> None:
        """Wrap one part's output without closing the underlying destination."""
        super().__init__()
        self.output = output
        self._link = ''

    def write(self, text: str) -> int:
        """SmoothWriter supplies whole ANSI tokens, but can split a link's label."""
        length = len(text)
        prefix = self._link
        text = re.sub(r'\x1b\]8;;([^\x1b]*)\x1b\\', self._track_link, text)
        self.output.write(prefix + text + ('\x1b]8;;\x1b\\' if self._link else ''))
        return length

    def _track_link(self, match: re.Match[str]) -> str:
        # Smoothing repeats metadata per chunk. Cap the destination so large
        # model-generated URLs cannot amplify terminal output without bound.
        self._link = match[0] if 0 < len(match[1]) <= MAX_LINK else ''
        return self._link or '\x1b]8;;\x1b\\'

    def flush(self) -> None:
        """Forward flushes without taking ownership of the terminal."""
        self.output.flush()


class PartWriter(SmoothWriter):
    """Types a streaming part out smoothly; a finished code block replaces its preview in one write.

    When the part ends, whatever is still being typed is written at once.
    """

    def commit(self, text: str) -> None:
        """Write what is still being typed, then `text`, at once."""
        self._flush_all()
        self._target.write(text)
        self._target.flush()

    async def close(self) -> None:
        """Write what is still being typed at once, so the next tool line or the prompt does not wait for it."""
        self._flush_all()
        await super().close()


def thinking_heading(console: Console) -> str:
    """The label reasoning starts with, styled for `console`."""
    with console.capture() as capture:
        console.print('Thinking ', style=theme.color(theme.THINKING), end='')
    return capture.get()


_MAX_CODE_CHARS = 64_000
"""Most fenced code lexed at once; a longer or unterminated block is highlighted in parts."""
_CODE_TAB = 4
_LINE_START_RE = re.compile(r'^(?!\Z)', re.MULTILINE)


class MarkdownPipeline:
    """Termflow's line parser and renderer, with code fences highlighted by Rich.

    With `preview`, for output a `MarkdownBlock` shows, a code block's lines appear as they arrive.
    The closing fence replaces them with the whole block lexed at once, so multiline strings and
    comments keep their state.
    """

    def __init__(
        self,
        *,
        output: IO[str],
        console: Console,
        thinking: bool,
        hyperlinks: bool,
        preview: bool = False,
        continuation: tuple[Parser, str] | None = None,
        mark_code: bool = False,
    ) -> None:
        """Render to `output` at `console`'s width.

        `mark_code`, only for output a `MarkdownBlock` shows, leaves code lines unwrapped with `CODE` before
        each, so the block can wrap or pan them.
        """
        self.output = output
        self.console = console
        self.thinking = thinking
        self.preview = preview
        self.mark_code = mark_code
        self._parser = Parser()
        self._rendered = io.StringIO()
        """What the events of one line rendered, written to `output` at once."""
        self._renderer = MarkdownRenderer(
            output=self._rendered,
            width=console.width,
            style=markdown_style(),
            features=RenderFeatures(clipboard=False, hyperlinks=hyperlinks, images=False),
            dim=thinking,
        )
        self._code_lines: list[str] = []
        self._code_chars = 0
        self._code_language = 'text'
        self._code_shown = False
        """Whether the open code block's lines are on screen as a preview."""
        self._code_split = False
        """Whether the open code block's opening rule and first part are already written."""
        if continuation is not None:
            self._parser, self._code_language = deepcopy(continuation)
        self._continued_fence = continuation is not None and self._parser.state.is_in_code()
        self._spaced = True
        """Whether a block starting now would follow a blank row, or nothing of this part."""
        self._fenced = False
        """Whether the last row painted closed a code block."""

    def continuation(self) -> tuple[Parser, str]:
        """Snapshot parsing context before finishing this display segment."""
        return deepcopy(self._parser), self._code_language

    def line(self, line: str) -> None:
        """Render one complete source line."""
        self._render_events(self._space_code(self._parser.parse_line(line)))

    def finish(self) -> None:
        """Close any open block, such as an unterminated fence."""
        self._render_events(self._space_code(self._parser.finalize()))

    def _space_code(self, events: list[ParseEvent]) -> list[ParseEvent]:
        """Add the blank row a code block needs before and after it when its source has none."""
        spaced: list[ParseEvent] = []
        for event in events:
            # Closing a list or quote paints no row, so a blank row before it still spaces what follows.
            paints = not isinstance(event, (ListItemEndEvent, ListEndEvent, BlockquoteEndEvent))
            opens = isinstance(event, CodeBlockStartEvent) and not self._spaced
            if paints and not isinstance(event, EmptyLineEvent) and (opens or self._fenced):
                spaced.append(EmptyLineEvent())
            spaced.append(event)
            if paints:
                self._spaced = isinstance(event, EmptyLineEvent)
                self._fenced = isinstance(event, CodeBlockEndEvent)
        return spaced

    def _render_events(self, events: list[ParseEvent]) -> None:
        for event in events:
            if isinstance(event, (CodeBlockStartEvent, CodeBlockLineEvent, CodeBlockEndEvent)):
                self._render_code(event)
            else:
                self._renderer.render(event)
        text = self._rendered.getvalue()
        self._rendered.seek(0)
        self._rendered.truncate()
        if DROP in text and isinstance(self.output, PartWriter):
            self.output.commit(text)
        elif text:
            self.output.write(text)
            self.output.flush()

    def _render_code(self, event: CodeBlockStartEvent | CodeBlockLineEvent | CodeBlockEndEvent) -> None:
        if isinstance(event, CodeBlockStartEvent):
            self._code_language = (event.language or 'text').split()[0]
            self._code_lines, self._code_chars, self._code_split = [], 0, False
            self._continued_fence = False
            if self.preview:
                self._show_code_rule()
        elif isinstance(event, CodeBlockLineEvent):
            # Code shows joiners and marks as escapes, as a command does, so copied code has no hidden characters.
            line = terminal_text(event.line)
            self._code_lines.append(line)
            self._code_chars += len(line) + 1
            if self._code_chars > _MAX_CODE_CHARS:
                self._write_code()
            elif self.preview:
                if not self._code_shown:
                    self._show_code_rule()
                # Lexed alone, a line inside a multiline string may be off until the fence lexes the block.
                self._rendered.write(self._code(line))
        elif self._continued_fence and not self._code_lines:
            # Steering immediately before the closing fence has no code left to display.
            self._continued_fence = False
        else:
            self._write_code(end=True)

    def _write_code(self, *, end: bool = False) -> None:
        """Replace the preview with the buffered lines lexed at once, closing the block at its `end`."""
        self._continued_fence = False
        if self._code_shown:
            self._rendered.write(DROP)
            self._code_shown = False
        if not self._code_split:
            self._rendered.write(self._code_rule())
        if self._code_lines or not self._code_split:
            self._rendered.write(self._code('\n'.join(self._code_lines)))
        if end:
            self._rendered.write(self._code_rule(end=True))
        self._code_lines, self._code_chars, self._code_split = [], 0, not end

    def _show_code_rule(self) -> None:
        self._rendered.write(PREVIEW + ('' if self._code_split else self._code_rule()))
        self._code_shown = True

    def _code_rule(self, *, end: bool = False) -> str:
        with self.console.capture() as capture:
            title = '' if end else Text(self._code_language)
            self.console.rule(title, align='left', style=theme.color(theme.MUTED))
        return capture.get()

    def _code(self, code: str) -> str:
        width = None
        if self.mark_code:
            width = max(self.console.width, *(cell_len(line.expandtabs(_CODE_TAB)) for line in code.split('\n')))
        with self.console.capture() as capture:
            self.console.print(
                Syntax(
                    code,
                    LANGUAGE_ALIASES.get(self._code_language.lower(), self._code_language.lower()),
                    theme=theme.syntax_theme(),
                    background_color='default',
                    word_wrap=True,
                    code_width=width,
                    tab_size=_CODE_TAB,
                ),
                style=Style(dim=self.thinking),
                crop=not self.mark_code,
            )
        rendered = capture.get()
        return _LINE_START_RE.sub(CODE, rendered) if self.mark_code else rendered


def render_markdown(
    *,
    source: str,
    width: int,
    thinking: bool,
    colors: ColorSystemName | None,
    continuation: tuple[Parser, str] | None = None,
    hyperlinks: bool = True,
    mark_code: bool = False,
) -> str:
    """Render a whole part as the stream did, for a width or theme it was not streamed at.

    `mark_code` is for a `MarkdownBlock` that shows the result as it is; see `MarkdownPipeline`.

    `colors` must be the stream console's colour system. Rich caches a style's ANSI codes on the
    shared style instance for the first colour system that renders it, so a replay in another
    system would change what the main console emits afterwards.
    """
    output = io.StringIO()
    source = terminal_text(source, keep=PROSE)
    console = Console(file=io.StringIO(), force_terminal=True, color_system=colors, width=width)
    if thinking and source:
        output.write(thinking_heading(console))
    markdown = MarkdownPipeline(
        output=LinkOutput(output=output),
        console=console,
        thinking=thinking,
        hyperlinks=hyperlinks,
        continuation=continuation,
        mark_code=mark_code,
    )
    *lines, rest = source.split('\n')
    for line in lines:
        markdown.line(line)
    if rest:
        markdown.line(rest)
    markdown.finish()
    return output.getvalue()


class StreamRenderer:
    """Stream text and dimmed reasoning through the same Markdown pipeline."""

    def __init__(
        self,
        console: Console,
        *,
        stop_loading: Callable[[], None],
        show_thinking: bool = True,
        smooth_seconds: float = 0.5,
        show_tool_output: bool = False,
        shell_lines: int = 20,
        grep_lines: int = 20,
        tool_arg_chars: int = 40,
        tool_calls: ToolCallDisplay = 'detailed',
        renderers: Sequence[Callable[[AgentStreamEvent], RenderableType | None]] = (),
        smooth: bool = True,
        is_background_handoff: Callable[[str], bool] | None = None,
        background_completion: BackgroundCompletionLookup | None = None,
    ) -> None:
        """`smooth=False` writes each part at once, for history that has already streamed.

        `is_background_handoff` is called with a tool result's call id and consumes the handoff it reports: it
        returns whether the result is the handoff of a call moved to the background, and removes that marker, so a
        later call for the same id returns `False`. Pax passes `Tasks.consume_background_handoff`.
        """
        self.console = console
        self.smooth = smooth
        self._renderers = tuple(renderers)
        self._sandbox_calls = SandboxCallOrder()
        self.show_tool_output = show_tool_output
        self.tool_arg_chars = tool_arg_chars
        self._live_handoff = is_background_handoff
        self._replayed_handoffs: set[str] = set()
        self._background_completion = background_completion
        self._tool_output = ToolOutput(
            console,
            shell_lines=shell_lines,
            show_output=show_tool_output,
            tool_calls=tool_calls,
        )
        self._grep_output = GrepOutput(self._tool_output, lines=grep_lines, show_output=show_tool_output)
        self._group = ToolCallGroup(console, colors=color_system(console)) if tool_calls == 'grouped' else None
        self._explored = ExploredGroup(self._tool_output)
        self._compaction = CompactionNotice()
        self.task_reports = TaskReports()
        self._delegations: set[str] = set()
        """Delegation calls in flight, whose outcome the task row already shows."""
        self.smooth_seconds = smooth_seconds
        self._thinking = False
        self._heading_printed = False
        self.show_thinking = show_thinking
        self.stop_loading = stop_loading
        self._writer: PartWriter | None = None
        self._markdown: MarkdownPipeline | None = None
        self._block: MarkdownBlock | None = None
        self._output: IO[str] | None = None
        """Where the console printed when the open part started."""
        self._buffer = ''
        self._index: int | None = None
        self.rendered_text: bool = False

    def _before_event(self) -> None:
        """Hook called at the start of every stream event before dispatch."""

    def _owns_delta(self, index: int) -> bool:
        """Whether a `PartDeltaEvent` for `index` belongs to the open part."""
        return index == self._index

    async def _end_non_text_part(self) -> None:
        """Finalize open text or thinking when a non-text part starts."""
        await self._drain()

    async def _end_part(self, index: int) -> None:
        """Finalize the open part if `index` matches it."""
        if index == self._index:
            await self._drain()

    async def _before_plugin_renderable(self, event: AgentStreamEvent) -> None:
        """Hook called right before a plugin-rendered event prints."""

    async def on_stream_event(self, event: AgentStreamEvent) -> None:
        """Bind this callback to `Session.on_stream_event`."""
        self._before_event()
        if isinstance(event, (PartStartEvent, FunctionToolCallEvent)):
            self.task_reports.close()
        if self._markdown is not None and self.console.file is not self._output:
            await self._follow_console(self._markdown)
        if await self._render_sandbox_call(event):
            return
        if await self._render_with_plugins(event):
            self._open_plugin_rendered_part(event)
            return
        if isinstance(event, CapabilityEvent) and await self._render_capability(event):
            return
        if await self._render_compaction_event(event):
            return
        event = native_stream_event(event) or event
        match event:
            case PartStartEvent() if isinstance(event.part, (TextPart, ThinkingPart)):
                await self._stream_part(event.index, event.part)
            case PartDeltaEvent() if self._owns_delta(event.index):
                self._feed_delta(event)
            case PartStartEvent():
                await self._end_non_text_part()
            case PartEndEvent():
                if event.index == self._index and isinstance(event.part, TextPart) and self._block is not None:
                    self._block.part = event.part
                await self._end_part(event.index)
            case FunctionToolCallEvent() | FunctionToolResultEvent():
                await self._render_tool(event)
            case EnqueuedMessagesEvent():
                await self._render_enqueued_messages(event)
            case _:
                pass

    async def _render_compaction_event(self, event: AgentStreamEvent) -> bool:
        """Render compaction lifecycle events and provider-streamed `CompactionPart` endings."""
        match event:
            case CompactionStartEvent():
                if not event.cancelled:
                    await self._start_compaction(compaction_start_label(event))
                return True
            case CompactionEndEvent():
                await self._finish_compaction(
                    label=compaction_end_label(event), summary=compaction_summary(event.record.part)
                )
                return True
            case PartEndEvent() if isinstance(event.part, CompactionPart):
                if is_effective_compaction(event.part):
                    await self.render_compaction_part(event.part)
                return True
            case _:
                return False

    async def _prepare_standalone_block(self) -> None:
        """Flush open output before a standalone transcript block, keeping an active compaction notice."""
        await self._drain()
        self._close_group()

    async def _start_compaction(self, label: str) -> None:
        await self._prepare_standalone_block()
        self.stop_loading()
        self._compaction.start(self.console, label=label, render_markdown=render_markdown)

    async def _finish_compaction(self, *, label: str, summary: str) -> None:
        await self._prepare_standalone_block()
        self.stop_loading()
        self._compaction.finish(self.console, label=label, summary=summary, render_markdown=render_markdown)

    async def render_compaction_part(self, part: CompactionPart) -> None:
        """Render a saved or provider-streamed `CompactionPart` as a collapsible marker."""
        await self._finish_compaction(label=compaction_part_label(part), summary=compaction_summary(part))

    async def _render_enqueued_messages(self, event: EnqueuedMessagesEvent) -> None:
        """Print a row for each peer message, settled background tool result or background task report `event` delivered."""
        for message in event.messages:
            for part in message.parts:
                if isinstance(part, PeerMessagePart):
                    await self.print_renderable(peer_message_row(part))
                elif isinstance(part, BackgroundToolResultPart):
                    info = (
                        self._background_completion(event.enqueue_id)
                        if self._background_completion is not None
                        else None
                    )
                    await self.render_background_completion(part, info=info)
                elif isinstance(part, TaskOutputPart):
                    await self.render_task_report(part)

    async def render_background_completion(
        self, part: BackgroundToolResultPart, *, info: BackgroundCompletionInfo | None = None
    ) -> None:
        """Render a delivered or replayed background tool result."""
        await self._prepare_standalone_block()
        self.stop_loading()
        self._tool_output.render_background_completion(part, info)

    def replay_background_handoff(self, tool_call_id: str) -> None:
        """Show the next result for `tool_call_id` as a background handoff, for a restored conversation."""
        self._replayed_handoffs.add(tool_call_id)

    def _consume_background_handoff(self, tool_call_id: str) -> bool:
        """Consume a replayed or live handoff for `tool_call_id`, returning whether this result is one."""
        if tool_call_id in self._replayed_handoffs:
            self._replayed_handoffs.discard(tool_call_id)
            return True
        return self._live_handoff is not None and self._live_handoff(tool_call_id)

    async def render_task_report(self, part: TaskOutputPart) -> None:
        """Render a delivered or replayed background task report."""
        await self._prepare_standalone_block()
        self.stop_loading()
        self.task_reports.print(self.console, part, render_markdown=render_markdown)

    def _open_plugin_rendered_part(self, event: AgentStreamEvent) -> None:
        """Open a text or thinking part a plugin rendered the start of, so the rest of it streams as usual."""
        if not (isinstance(event, PartStartEvent) and isinstance(event.part, (TextPart, ThinkingPart))):
            return
        self._thinking = isinstance(event.part, ThinkingPart)
        self._index = event.index
        self._start_part()
        if isinstance(event.part, TextPart):
            self.rendered_text = True

    async def _stream_part(self, index: int, part: TextPart | ThinkingPart) -> None:
        """Start streaming a text or thinking part, unless it is reasoning the user hid."""
        self._compaction.cancel()
        await self._drain()
        self.stop_loading()
        thinking = isinstance(part, ThinkingPart)
        if thinking and not self.show_thinking:
            return
        self._thinking = thinking
        self._index = index
        self._start_part()
        self._feed(part.content)
        if not thinking:
            self.rendered_text = True

    def _feed_delta(self, event: PartDeltaEvent) -> None:
        match event.delta:
            case TextPartDelta():
                self._feed(event.delta.content_delta)
            case ThinkingPartDelta():
                self._feed(event.delta.content_delta or '')
            case _:
                pass

    async def _render_capability(self, event: CapabilityEvent) -> bool:
        """Return whether the event was handled. A diff ends the tool-call group."""
        await self._drain()
        if self._tool_output.prints_diff(event):
            self._close_group()
        return self._tool_output.render(event)

    async def _render_sandbox_call(self, event: AgentStreamEvent) -> bool:
        """Render a call from inside `run_code` like a direct one."""
        tool_events = self._sandbox_calls.tool_events(event)
        if tool_events is None:
            return False
        for tool_event in tool_events:
            if not await self._render_with_plugins(tool_event):
                await self._render_tool(tool_event)
        return True

    async def _render_tool(self, event: FunctionToolCallEvent | FunctionToolResultEvent) -> None:
        self._compaction.cancel()
        await self._drain()
        self.stop_loading()
        self._render_tool_event(event)

    def _render_tool_event(self, event: FunctionToolCallEvent | FunctionToolResultEvent) -> None:
        if isinstance(event, FunctionToolResultEvent):
            self._render_result(event)
        elif isinstance(event, DelegationToolCallEvent):
            self._delegations.add(event.part.tool_call_id)
        else:
            self._render_call(event)

    def _render_result(self, event: FunctionToolResultEvent) -> None:
        """A grouped style counts calls only; otherwise a failure gets its row, after the explored group it ends."""
        delegated = event.part.tool_call_id in self._delegations
        self._delegations.discard(event.part.tool_call_id)
        if self._consume_background_handoff(event.part.tool_call_id):
            self._explored.close()
            if self._group is not None:
                self._group.close()
            self._grep_output.discard(event.part.tool_call_id)
            self._tool_output.render_background_handoff(event.part.tool_call_id, name=event.part.tool_name)
            self._tool_output.discard_call(event.part.tool_call_id)
            return
        if event.part.outcome != 'success':
            self._explored.close()
        if self._group is None and not delegated and not self._grep_output.render(event):
            self._tool_output.render_result(event)
        self._tool_output.discard_call(event.part.tool_call_id)

    def _render_call(self, event: FunctionToolCallEvent) -> None:
        if self._group is not None:
            if not self._tool_output.prints_diff(event):
                self._tool_output.separate()
                self._group.add(event.part.tool_name)
                return
            # A count would repeat the header its diff prints under.
            self._group.close()
        elif self._explored.add(event.part, grep_shown=self._grep_output.show_output, arg_chars=self.tool_arg_chars):
            return
        self._explored.close()
        if self._grep_output.render(event):
            return
        if not self._tool_output.render_call(event):
            name = ''.join(char if char.isprintable() else ' ' for char in event.part.tool_name)
            arguments = tool_arguments_text(event.part.args_as_dict(), max_chars=self.tool_arg_chars)
            self._tool_output.header(event.part.tool_call_id, name=name, argument=arguments)

    async def print_renderable(self, renderable: RenderableType) -> None:
        """Finish open output and print a standalone renderable followed by a blank line."""
        self._compaction.cancel()
        await self.finish()
        self.stop_loading()
        print_row(self.console, renderable)
        self.console.print()

    async def pause(self) -> None:
        """Flush open output before a full-screen widget borrows the screen."""
        await self.finish()

    async def _render_with_plugins(self, event: AgentStreamEvent) -> bool:
        for renderer in self._renderers:
            renderable = renderer(event)
            if renderable is not None:
                await self._before_plugin_renderable(event)
                await self.print_renderable(renderable)
                return True
        return False

    async def _follow_console(self, markdown: MarkdownPipeline) -> None:
        """Go on with the open part where the console prints now, as when the terminal shows another session."""
        index, thinking, buffer = self._index, self._thinking, self._buffer
        continuation = markdown.continuation()
        self._carry_buffer()
        # A trailing blank line would land on the new surface, inside the part.
        await self._drain_markdown()
        self._close_group()
        self._index, self._thinking = index, thinking
        self._start_part(continuation)
        self._buffer = buffer
        if self._block is not None:
            self._block.extend(buffer)

    def _carry_buffer(self) -> None:
        """Take the line still arriving out of the open part, as it goes where the rest of the part does."""
        if self._block is not None and self._block.source is not None:
            self._block.source = self._block.source.removesuffix(self._buffer)
        self._buffer = ''

    def _start_part(self, continuation: tuple[Parser, str] | None = None) -> None:
        # Before the part's transcript item opens, so the blank line lands above it.
        self._tool_output.separate()
        surface = self._output = self.console.file
        self._block = (
            surface.markdown(
                render=partial(
                    render_markdown,
                    thinking=self._thinking,
                    colors=color_system(self.console),
                    continuation=continuation,
                    mark_code=True,
                ),
                width=self.console.width,
                streaming=True,
            )
            if isinstance(surface, PromptSurface)
            else None
        )
        output = self._block or self.console.file
        if self.console.is_terminal:
            output = LinkOutput(output=output)
            if self.smooth:
                self._writer = self._make_writer(output)
                self._writer.start()
        self._markdown = MarkdownPipeline(
            output=self._writer or output,  # pyright: ignore[reportArgumentType]
            console=self.console,
            thinking=self._thinking,
            hyperlinks=self.console.is_terminal,
            # History replays whole parts, so there is nothing to show early.
            preview=self._block is not None and self.smooth,
            continuation=continuation,
            mark_code=self._block is not None,
        )

    def _make_writer(self, output: IO[str]) -> PartWriter:
        """Reasoning keeps Code Puppy's slower thinking pace; responses use the configured catch-up."""
        if self._thinking:
            return PartWriter(output, tick_interval=0.02, catch_up_seconds=0.4, min_chars_per_tick=2)
        return PartWriter(output, tick_interval=0.012, catch_up_seconds=self.smooth_seconds, min_chars_per_tick=1)

    def _feed(self, content: str) -> None:
        content = terminal_text(content, keep=PROSE)
        if content and not self._heading_printed:
            # Only a part that shows something ends the group; reasoning can arrive with no text.
            self._close_group()
        if self._block is not None:
            self._block.extend(content)
        if content and not self._heading_printed:
            if self._thinking:
                # No newline: the rendered reasoning continues on the heading's line.
                (self._writer or self._block or self.console.file).write(thinking_heading(self.console))
            self._heading_printed = True
        self._buffer += content
        while '\n' in self._buffer:
            line, self._buffer = self._buffer.split('\n', 1)
            self._line(line)

    def _line(self, line: str) -> None:
        assert self._markdown is not None
        self._markdown.line(line)

    async def _finish_for_echo(self) -> None:
        await self.finish()

    def _resume_after_echo(self, *, index: int | None, thinking: bool, continuation: tuple[Parser, str] | None) -> None:
        if index is not None:
            self._index = index
            self._thinking = thinking
            self._start_part(continuation)

    async def echo_prompt(self, text: str) -> None:
        """Print a steering prompt between streamed chunks without ending the active part."""
        index, thinking = self._index, self._thinking
        if self._buffer:
            self._line(self._buffer)
            self._buffer = ''
        continuation = self._markdown.continuation() if self._markdown is not None else None
        await self._finish_for_echo()
        print_prompt(self.console, text)
        self._resume_after_echo(index=index, thinking=thinking, continuation=continuation)

    async def finish(self) -> None:
        """Drain rendered Markdown and end any tool-call group before a plugin rendering, a widget, or the prompt appears."""
        self._compaction.cancel()
        await self._drain()
        self._close_group()

    def _close_group(self) -> None:
        """End what tool output left open: a group's line, or the blank line a header owes."""
        self._tool_output.separate()
        self._explored.close()
        if self._group is not None:
            self._group.close()

    async def _drain_markdown(self) -> bool:
        """Flush the open Markdown part and return whether it rendered visible text."""
        if self._buffer:
            self._line(self._buffer)
        if self._markdown is not None:
            self._markdown.finish()
        writer, self._writer = self._writer, None
        visible, block = self._heading_printed, self._block
        self._reset()
        try:
            if writer is not None:
                await writer.close()
        finally:
            # A cancelled close leaves the streamed rows; nothing else can reach the block to end it.
            if block is not None:
                block.end()
        return visible

    async def _drain(self) -> None:
        """Flush the open Markdown part. Tool calls keep counting into their group around it."""
        if await self._drain_markdown():
            self.console.print()
        self.console.file.flush()

    async def abort(self) -> None:
        """Discard pending output on cancellation and let the drainer terminate."""
        self._compaction.cancel()
        self._tool_output.abort()
        self._close_group()
        if self._block is not None:
            self._block.abort()
        writer, self._writer = self._writer, None
        self._reset()
        if writer is not None:
            writer.abort()
        await anyio.sleep(0)

    def _reset(self) -> None:
        self._heading_printed = False
        self._buffer = ''
        self._markdown = None
        self._block = None
        self._output = None
        self._index = None

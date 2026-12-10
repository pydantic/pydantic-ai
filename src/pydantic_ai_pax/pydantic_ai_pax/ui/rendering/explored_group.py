"""Consecutive context-gathering calls, collapsed in the live prompt into one `● Explored …` line Ctrl+O expands."""

from __future__ import annotations

import io
from collections import Counter
from functools import partial

from rich.console import Console
from rich.text import Text

from pydantic_ai import ToolCallPart
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import MarkdownBlock
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.grep_output import grep_argument
from pydantic_ai_pax.ui.rendering.tool_output import (
    EXPAND_HINT,
    ColorSystemName,
    ToolOutput,
    color_system,
    inspection_argument,
    terminal_text,
    tool_arguments_text,
)

_FILE, _LISTING, _SEARCH = ('file', 'files'), ('listing', 'listings'), ('search', 'searches')
GATHERING_NOUNS: dict[str, tuple[str, str]] = {
    'read_file': _FILE,
    'file_info': _FILE,
    'list_directory': _LISTING,
    'list_files': _LISTING,
    'find_files': _SEARCH,
    'search_files': _SEARCH,
    'grep': _SEARCH,
}

GATHERING_TOOLS = frozenset(GATHERING_NOUNS)
"""Tools whose consecutive calls share one line: harness `FileSystem`'s `READ_ONLY_TOOL_NAMES`, each with its noun."""


def call_source(name: str, argument: str) -> str:
    """One call's line in a group's source."""
    return f'{terminal_text(name, keep="")}\t{terminal_text(argument, keep="")}\n'


def explored_ansi(*, source: str, width: int, colors: ColorSystemName | None, expanded: bool) -> str:
    """The group's line, and with `expanded` each call under it; `source` holds one `call_source` line per call.

    A source that `close` ended with an empty line gets the group's blank line too. `colors` must be the
    stream console's colour system; see `render_markdown`.
    """
    calls = [line.partition('\t')[::2] for line in source.splitlines() if line]
    counts = Counter(GATHERING_NOUNS[name] for name, _ in calls)
    summary = ', '.join(f'{count} {one if count == 1 else many}' for (one, many), count in counts.items())
    muted, accent = theme.color(theme.MUTED), theme.color(theme.ACCENT)
    output = io.StringIO()
    console = Console(file=output, force_terminal=True, color_system=colors, width=width)
    head = Text.assemble(('● ', muted), ('Explored', accent), (f' {summary}', muted))
    if not expanded and head.cell_len + len(EXPAND_HINT) + 3 <= width:
        head.append(f' · {EXPAND_HINT}', style=muted)
    console.print(head, overflow='ellipsis', no_wrap=True)
    if expanded:
        for index, (name, argument) in enumerate(calls):
            # Printed whole: the transcript wraps it, so a long path stays readable.
            console.print(_call_row(name, argument, first=index == 0), no_wrap=True, overflow='ignore', crop=False)
    if source.endswith('\n\n'):
        console.print()
    return output.getvalue()


def _call_row(name: str, argument: str, *, first: bool) -> Text:
    row = Text.assemble(('  ⎿ ' if first else '    ', theme.color(theme.MUTED)), (name, theme.color(theme.ACCENT)))
    if argument:
        row.append(f' {argument}', style=theme.color(theme.MUTED))
    return row


class ExploredGroup:
    """Show consecutive `GATHERING_TOOLS` calls as `● Explored 3 files, 2 searches`, and each call on Ctrl+O.

    The line is its own transcript item in the live prompt, rendered from its source, so it grows in
    place, renders again for a new width or theme, and output printed while it is open lands after it.
    Elsewhere nothing could expand it, so `add` declines and each call keeps its own header.
    """

    def __init__(self, tool_output: ToolOutput) -> None:
        """Group calls printed to `tool_output`'s console, which pays a header's blank line and names failed calls."""
        self.tool_output = tool_output
        self.console = tool_output.console
        self._block: MarkdownBlock | None = None
        self._surface: PromptSurface | None = None

    def add(self, part: ToolCallPart, *, grep_shown: bool, arg_chars: int) -> bool:
        """Add a gathering call to the open group, or start one; `False` when the call keeps its own header.

        A `grep` whose results are shown (`grep_shown`) keeps its header above them. Arguments that do not
        validate are listed as `tool_arguments_text` would, values clipped to `arg_chars`.
        """
        surface = self.console.file
        gathering = part.tool_name in GATHERING_TOOLS and not (part.tool_name == 'grep' and grep_shown)
        if not (gathering and self.console.is_terminal and isinstance(surface, PromptSurface)):
            return False
        argument = grep_argument(part) or inspection_argument(part)
        if argument is None:
            argument = tool_arguments_text(part.args_as_dict(), max_chars=arg_chars).plain
        self.tool_output.separate()
        self.tool_output.name_call(part.tool_call_id, f'{part.tool_name} {argument}'.rstrip())
        if surface is not self._surface:
            # The terminal shows another session now; the group stays in the transcript it started in.
            self.close()
        if self._block is None:
            render = partial(explored_ansi, colors=color_system(self.console))
            self._block = surface.markdown(
                render=partial(render, expanded=False),
                width=self.console.width,
                expanded=partial(render, expanded=True),
            )
            self._surface = surface
        self._block.extend(call_source(part.tool_name, argument))
        return True

    def close(self) -> None:
        """End the group with a blank line, like any other tool output. Does nothing when none is open."""
        if self._block is not None:
            self._block.extend('\n')
        self._block = None
        self._surface = None

"""Compact stream renderer: folds each turn's process into `CompactTranscript` while streaming the final reply."""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import anyio
from rich.console import Console, RenderableType

from pydantic_ai import (
    AgentStreamEvent,
    CapabilityEvent,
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
from pydantic_ai_pax.config import ToolCallDisplay
from pydantic_ai_pax.runtime.sandbox_calls import DelegationToolCallEvent, SandboxCallStartedEvent
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import MarkdownBlock
from pydantic_ai_pax.ui.rendering.compact_transcript import CompactTranscript
from pydantic_ai_pax.ui.rendering.native_tool_calls import native_stream_event
from pydantic_ai_pax.ui.rendering.rendering import MarkdownPipeline, StreamRenderer, print_prompt, render_markdown
from pydantic_ai_pax.ui.rendering.tool_output import color_system

_MAX_PROVISIONAL_CHARS = 4_000_000
"""Per-segment cap on non-live buffered compact reply text, matching `TranscriptBuffer.max_chars`."""
_MAX_PROVISIONAL_PARTS = 256
"""Per-segment cap on staged provisional text parts before merging into the latest slot."""


@dataclass
class _ProvisionalText:
    """Assistant text streamed or buffered before we know whether another tool call will fold it."""

    text: str = ''
    has_text: bool = False
    block_ref: weakref.ref[MarkdownBlock] | None = None


class CompactStreamRenderer(StreamRenderer):
    """Stream a turn in compact mode: bounded process block between prompt and final reply, expanded by Ctrl+O."""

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
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Configure compact turn layout for `console`; `clock` times thinking steps when `smooth` is true."""
        super().__init__(
            console,
            stop_loading=stop_loading,
            show_thinking=show_thinking,
            smooth_seconds=smooth_seconds,
            show_tool_output=show_tool_output,
            shell_lines=shell_lines,
            grep_lines=grep_lines,
            tool_arg_chars=tool_arg_chars,
            tool_calls=tool_calls,
            renderers=renderers,
            smooth=smooth,
        )
        self._compact = CompactTranscript(
            console,
            tool_arg_chars=tool_arg_chars,
            shell_lines=shell_lines,
            measure_thinking=smooth,
            clock=clock,
            render_markdown=render_markdown,
        )
        self._compact_thinking_index: int | None = None
        self._provisional_texts: list[_ProvisionalText] = []
        self._provisional_chars = 0

    async def on_stream_event(self, event: AgentStreamEvent) -> None:
        """Bind this callback to `Session.on_stream_event`."""
        self._compact.follow_console()
        if self._markdown is not None and self.console.file is not self._output:
            await self._follow_console(self._markdown)
        if await self._render_sandbox_call(event):
            return
        if await self._render_with_plugins(event):
            self._open_plugin_rendered_part(event)
            return
        if isinstance(event, CapabilityEvent) and await self._render_capability(event):
            return
        event = native_stream_event(event) or event
        match event:
            case PartStartEvent() if isinstance(event.part, (TextPart, ThinkingPart)):
                await self._stream_part(event.index, event.part)
            case PartDeltaEvent() if event.index == self._index or event.index == self._compact_thinking_index:
                self._feed_delta(event)
            case PartStartEvent():
                self._end_compact_thinking()
                await self._drain()
            case PartEndEvent() if event.index == self._compact_thinking_index:
                self._end_compact_thinking()
            case PartEndEvent() if event.index == self._index:
                await self._drain()
            case FunctionToolCallEvent() | FunctionToolResultEvent():
                await self._render_tool(event)
            case _:
                pass

    def _open_plugin_rendered_part(self, event: AgentStreamEvent) -> None:
        """Open a text or thinking part a plugin rendered the start of, so the rest of it streams as usual."""
        if not (isinstance(event, PartStartEvent) and isinstance(event.part, (TextPart, ThinkingPart))):
            return
        if isinstance(event.part, ThinkingPart):
            if self.show_thinking:
                self._compact_thinking_index = event.index
                self._compact.start_thinking('')
            return
        self._thinking = False
        self._index = event.index
        if self._can_stream_compact_text():
            self._start_part()
            self._append_provisional('', block=self._block)
        else:
            self._append_provisional('')
        self.rendered_text = True

    async def _stream_part(self, index: int, part: TextPart | ThinkingPart) -> None:
        """Start streaming a text part or fold a thinking part into the compact process block."""
        self._end_compact_thinking()
        await self._drain()
        self.stop_loading()
        if isinstance(part, ThinkingPart):
            if self.show_thinking:
                await self._fold_provisional_text()
                self._compact_thinking_index = index
                self._compact.start_thinking(part.content)
            return
        self._thinking = False
        self._index = index
        if self._can_stream_compact_text():
            if part.content and self._compact.has_entries:
                self._compact.set_trailing_blank(True)
            self._start_part()
            self._append_provisional(part.content, block=self._block)
            self._feed(part.content)
        else:
            self._append_provisional(part.content)
        if part.content:
            self.rendered_text = True

    def _feed_delta(self, event: PartDeltaEvent) -> None:
        match event.delta:
            case TextPartDelta():
                self._feed_compact_text(event.delta.content_delta)
            case ThinkingPartDelta():
                self._compact.feed_thinking(event.delta.content_delta or '')
            case _:
                pass

    async def _render_capability(self, event: CapabilityEvent) -> bool:
        """Fold provisional text when a capability event begins a visible action, then delegate to `CompactTranscript`."""
        if self._compact.starts_action(event):
            self._end_compact_thinking()
            await self._fold_provisional_text()
        return self._compact.handle_capability(event)

    async def _render_sandbox_call(self, event: AgentStreamEvent) -> bool:
        """Hide enclosing sandbox wrapper calls before expanding nested calls through the base orderer."""
        if isinstance(event, SandboxCallStartedEvent):
            self._compact.note_sandbox_parent(event.call.tool_call_id)
        return await super()._render_sandbox_call(event)

    async def _render_tool(self, event: FunctionToolCallEvent | FunctionToolResultEvent) -> None:
        self._end_compact_thinking()
        self.stop_loading()
        if isinstance(event, FunctionToolResultEvent):
            delegated = event.part.tool_call_id in self._delegations
            self._delegations.discard(event.part.tool_call_id)
            if not delegated:
                self._compact.add_tool_result(event)
        elif isinstance(event, DelegationToolCallEvent):
            self._delegations.add(event.part.tool_call_id)
        else:
            await self._fold_provisional_text()
            self._compact.add_tool_call(event)

    async def print_renderable(self, renderable: RenderableType) -> None:
        """Flush the current compact segment and print a standalone renderable followed by a blank line."""
        self._end_compact_thinking()
        await self._drain()
        self._flush_compact_segment(break_only=True)
        self.stop_loading()
        self.console.print(renderable)
        self.console.print()

    async def pause(self) -> None:
        """Drain active text before a full-screen widget borrows the screen without dropping in-flight compact state."""
        await self._drain()

    async def _render_with_plugins(self, event: AgentStreamEvent) -> bool:
        for renderer in self._renderers:
            renderable = renderer(event)
            if renderable is not None:
                if not (isinstance(event, PartStartEvent) and isinstance(event.part, TextPart)):
                    await self._fold_provisional_text()
                await self.print_renderable(renderable)
                return True
        return False

    async def _follow_console(self, markdown: MarkdownPipeline) -> None:
        """Move an open provisional text part to the console's new output without losing its buffered text."""
        index, thinking, buffer = self._index, self._thinking, self._buffer
        continuation = markdown.continuation()
        self._buffer = ''
        await self._drain()
        self._index, self._thinking = index, thinking
        if buffer and self._provisional_texts and self._provisional_texts[-1].text.endswith(buffer):
            self._provisional_texts[-1].text = self._provisional_texts[-1].text.removesuffix(buffer)
            self._provisional_chars = max(0, self._provisional_chars - len(buffer))
        if self._can_stream_compact_text():
            self._start_part(continuation)
            self._append_provisional(buffer, block=self._block)
            self._buffer = buffer
            assert self._block is not None
            self._block.extend(buffer)
        else:
            self._append_provisional(buffer)

    async def echo_prompt(self, text: str) -> None:
        """Print a steering prompt between streamed chunks while preserving in-flight compact correlation."""
        index, compact_thinking = self._index, self._compact_thinking_index
        if self._buffer:
            self._line(self._buffer)
            self._buffer = ''
        continuation = self._markdown.continuation() if self._markdown is not None else None
        self._end_compact_thinking()
        await self._drain()
        self._flush_compact_segment(break_only=True)
        print_prompt(self.console, text)
        if compact_thinking is not None:
            self._compact_thinking_index = compact_thinking
            self._compact.start_thinking('')
        elif index is not None:
            self._index, self._thinking = index, False
            if self.console.is_terminal and isinstance(self.console.file, PromptSurface):
                self._start_part(continuation)
                self._append_provisional('', block=self._block)
            else:
                self._append_provisional('')

    async def finish(self) -> None:
        """Finalize the open turn's compact process block and flush the final reply."""
        self._end_compact_thinking()
        await self._drain()
        self._flush_compact_segment(break_only=False)

    async def _drain(self) -> None:
        await self._drain_markdown()
        self.console.file.flush()

    async def abort(self) -> None:
        """Freeze partial output on cancellation and close the compact process block."""
        self._end_compact_thinking()
        if self._block is not None:
            self._block.abort()
        writer, self._writer = self._writer, None
        self._reset()
        if writer is not None:
            writer.abort()
        self._compact.close(trailing_blank=True)
        self._clear_provisional()
        await anyio.sleep(0)

    def _end_compact_thinking(self) -> None:
        if self._compact_thinking_index is not None:
            self._compact_thinking_index = None
            self._compact.end_thinking()

    def _can_stream_compact_text(self) -> bool:
        """Whether a live text block can append directly without jumping ahead of buffered off-surface text."""
        return (
            self.console.is_terminal
            and isinstance(self.console.file, PromptSurface)
            and not any(item.block_ref is None and item.text for item in self._provisional_texts)
        )

    def _bound_provisional(self, text: str, *, live: bool) -> str:
        """Bound provisional text to the fold budget while live, or the transcript cap while buffered off-surface."""
        limit = self._compact.max_expanded_chars if live else _MAX_PROVISIONAL_CHARS
        remaining = max(0, limit - self._provisional_chars)
        kept = text[:remaining]
        self._provisional_chars += len(kept)
        return kept

    def _append_provisional(self, text: str, *, block: MarkdownBlock | None = None) -> None:
        kept = self._bound_provisional(text, live=block is not None)
        if len(self._provisional_texts) >= _MAX_PROVISIONAL_PARTS:
            if block is None and self._provisional_texts[-1].block_ref is None:
                self._provisional_texts[-1].text += kept
                self._provisional_texts[-1].has_text = self._provisional_texts[-1].has_text or bool(text)
                return
            self._provisional_texts.pop(0)
        self._provisional_texts.append(
            _ProvisionalText(
                text=kept,
                has_text=bool(text),
                block_ref=weakref.ref(block) if block is not None else None,
            )
        )

    def _clear_provisional(self) -> None:
        self._provisional_texts.clear()
        self._provisional_chars = 0

    def _feed_compact_text(self, delta: str) -> None:
        if delta:
            item = self._provisional_texts[-1]
            item.has_text = True
            item.text += self._bound_provisional(delta, live=item.block_ref is not None)
            self.rendered_text = True
            if self._markdown is not None:
                if self._compact.has_entries:
                    self._compact.set_trailing_blank(True)
                self._feed(delta)

    async def _fold_provisional_text(self) -> None:
        if not self._provisional_texts:
            return
        writer, self._writer = self._writer, None
        self._reset()
        if writer is not None:
            writer.abort()
            await anyio.sleep(0)
        for item in self._provisional_texts:
            if item.block_ref is not None and (block := item.block_ref()) is not None:
                block.clear()
            if item.text.strip():
                self._compact.add_note(item.text)
        self._clear_provisional()
        self.rendered_text = False
        self._compact.set_trailing_blank(False)

    def _flush_compact_segment(self, *, break_only: bool) -> None:
        if break_only:
            self._compact.break_block(trailing_blank=True)
        else:
            self._compact.close(trailing_blank=True)
        live_shown = False
        for item in self._provisional_texts:
            if item.block_ref is not None:
                if item.has_text:
                    live_shown = True
                elif (block := item.block_ref()) is not None:
                    block.clear()
            elif item.text:
                self._write_compact_text(item.text)
                live_shown = False
        if live_shown:
            self.console.print()
        self._clear_provisional()
        self.console.file.flush()

    def _write_compact_text(self, text: str) -> None:
        rendered = render_markdown(
            source=text,
            width=self.console.width,
            thinking=False,
            colors=color_system(self.console),
            hyperlinks=self.console.is_terminal,
        )
        self.console.file.write(rendered)
        self.console.print()

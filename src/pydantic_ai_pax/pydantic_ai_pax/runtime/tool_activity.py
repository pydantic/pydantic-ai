"""Live foreground tool-call progress for Pax's panel: elapsed time, shell output tail, nested calls, and quiet-for."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from dataclasses import dataclass

from pydantic_ai import AgentStreamEvent, FunctionToolCallEvent, FunctionToolResultEvent
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent
from pydantic_ai_pax.runtime.sandbox_calls import (
    DelegationCallStartedEvent,
    DelegationToolCallEvent,
    SandboxCallFinishedEvent,
    SandboxCallStartedEvent,
)
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.duration import format_duration
from pydantic_ai_pax.ui.rendering.tool_output import one_line, terminal_text

TOOL_PANEL_DELAY = 1.5
"""Seconds a foreground tool call runs before showing a live panel row, matching `TOOL_HINT_DELAY`."""
QUIET_AFTER = 15.0
"""Seconds without shell output before the live row replaces the tail with a `quiet <duration>` signal."""
_MAX_TAIL_CHARS = 160
"""Maximum characters kept per in-memory tail line."""
_MAX_ARG_CHARS = 60
"""Maximum characters shown for a call's inline argument preview."""


@dataclass
class LiveToolCall:
    """In-flight foreground tool call state for live panel display."""

    call_id: str
    tool_name: str
    started_at: float
    argument: str = ''
    is_shell: bool = False
    nested_name: str = ''
    nested_argument: str = ''
    nested_call_id: str | None = None
    nested_is_shell: bool = False
    line_count: int = 0
    last_line: str = ''
    pending_line: str = ''
    carriage_return: bool = False
    last_output_at: float | None = None


def _clip(text: str, limit: int) -> str:
    clean = ' '.join(terminal_text(text, keep='').split())
    return clean if len(clean) <= limit else f'{clean[: limit - 1]}…'


def _first_non_empty(text: str, *, limit: int = _MAX_ARG_CHARS) -> str:
    for raw in text.splitlines():
        if stripped := raw.strip():
            return _clip(stripped, limit)
    return ''


def _argument_preview(event: FunctionToolCallEvent) -> str:
    args = event.part.args_as_dict()
    for key in ('command', 'path', 'pattern', 'query', 'url'):
        if isinstance(value := args.get(key), str) and (preview := _first_non_empty(value)):
            return preview
    return ''


def _feed_shell_output(call: LiveToolCall, text: str, *, now: float) -> None:
    """Update a call's in-memory output tail and line count from a masked `CommandOutputEvent` chunk."""
    if not text:
        return
    call.last_output_at = now
    for char in text:
        if char == '\n':
            call.line_count += 1
            if cleaned := _clip(call.pending_line, _MAX_TAIL_CHARS):
                call.last_line = cleaned
            call.pending_line = ''
            call.carriage_return = False
        elif char == '\r':
            call.carriage_return = True
        else:
            if call.carriage_return:
                call.pending_line = ''
                call.carriage_return = False
            if len(call.pending_line) < _MAX_TAIL_CHARS:
                call.pending_line += char


def _shell_status(call: LiveToolCall, *, now: float, quiet_after: float) -> str:
    """The tail line or `quiet <duration>` marker plus line count for a running shell call."""
    parts: list[str] = []
    if call.last_output_at is not None and (quiet := now - call.last_output_at) >= quiet_after:
        parts.append(f'quiet {format_duration(quiet)}')
    else:
        tail = call.last_line or _clip(call.pending_line, _MAX_TAIL_CHARS)
        if tail:
            parts.append(tail)
    if call.line_count:
        noun = 'line' if call.line_count == 1 else 'lines'
        parts.append(f'{call.line_count:,} {noun}')
    return ' · '.join(parts)


class ToolActivityTracker:
    """Track running foreground tool calls to show elapsed time, shell output tails, and nested calls."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        delay: float = TOOL_PANEL_DELAY,
        quiet_after: float = QUIET_AFTER,
    ) -> None:
        self.clock = clock
        self.delay = delay
        self.quiet_after = quiet_after
        self._calls: dict[str, LiveToolCall] = {}

    def observe(self, event: AgentStreamEvent) -> None:
        """Update in-flight foreground tool state from a turn's stream event."""
        match event:
            case DelegationToolCallEvent() | DelegationCallStartedEvent():
                return
            case FunctionToolCallEvent():
                self._start_call(event)
            case FunctionToolResultEvent():
                self._calls.pop(event.part.tool_call_id, None)
            case SandboxCallStartedEvent():
                self._start_nested(event)
            case SandboxCallFinishedEvent():
                self._finish_nested(event)
            case CommandStartedEvent():
                self._command_started(event)
            case CommandOutputEvent():
                self._command_output(event)
            case CommandFinishedEvent():
                self._command_finished(event)
            case _:
                return

    def clear(self) -> None:
        """Drop all foreground call state once a turn ends or is cancelled."""
        self._calls.clear()

    def rows(self, glyph: str, *, exclude: Collection[str] = ()) -> tuple[str, ...]:
        """Styled live-panel rows for foreground tool calls running at least `self.delay` seconds."""
        now = self.clock()
        return tuple(
            self._format_row(call, glyph=glyph, now=now)
            for call in self._calls.values()
            if call.call_id not in exclude and now - call.started_at >= self.delay
        )

    def _start_call(self, event: FunctionToolCallEvent) -> None:
        call_id = event.part.tool_call_id
        if call_id in self._calls:
            return
        now = self.clock()
        is_shell = event.part.tool_name == 'shell'
        self._calls[call_id] = LiveToolCall(
            call_id=call_id,
            tool_name=one_line(event.part.tool_name),
            started_at=now,
            argument=_argument_preview(event),
            is_shell=is_shell,
            last_output_at=now if is_shell else None,
        )

    def _start_nested(self, event: SandboxCallStartedEvent) -> None:
        parent_id = event.call.tool_call_id.rpartition('__')[0]
        parent = self._calls.get(parent_id)
        if parent is None:
            return
        now = self.clock()
        is_shell = event.call.tool_name == 'shell'
        parent.nested_call_id = event.call.tool_call_id
        parent.nested_name = one_line(event.call.tool_name)
        parent.nested_argument = _argument_preview(FunctionToolCallEvent(event.call))
        parent.nested_is_shell = is_shell
        parent.line_count = 0
        parent.last_line = ''
        parent.pending_line = ''
        parent.carriage_return = False
        parent.last_output_at = now if is_shell else None

    def _finish_nested(self, event: SandboxCallFinishedEvent) -> None:
        parent_id = event.result.tool_call_id.rpartition('__')[0]
        parent = self._calls.get(parent_id)
        if parent is None or parent.nested_call_id != event.result.tool_call_id:
            return
        parent.nested_call_id = None
        parent.nested_name = ''
        parent.nested_argument = ''
        parent.nested_is_shell = False
        parent.line_count = 0
        parent.last_line = ''
        parent.pending_line = ''
        parent.carriage_return = False
        parent.last_output_at = None

    def _resolve_shell_target(self, tool_call_id: str | None) -> LiveToolCall | None:
        if tool_call_id is not None:
            if (direct := self._calls.get(tool_call_id)) is not None:
                return direct
            if (parent_id := tool_call_id.rpartition('__')[0]) and (parent := self._calls.get(parent_id)) is not None:
                return parent
        shell_calls = [call for call in self._calls.values() if call.is_shell or call.nested_is_shell]
        return shell_calls[0] if len(shell_calls) == 1 else None

    def _command_started(self, event: CommandStartedEvent) -> None:
        now = self.clock()
        command = _first_non_empty(event.command)
        target = self._resolve_shell_target(event.tool_call_id)
        if target is None:
            if event.tool_call_id is None:
                return
            self._calls[event.tool_call_id] = LiveToolCall(
                call_id=event.tool_call_id,
                tool_name='shell',
                started_at=now,
                argument=command,
                is_shell=True,
                last_output_at=now,
            )
            return
        if event.tool_call_id is not None and event.tool_call_id == target.call_id:
            target.is_shell = True
            target.argument = command or target.argument
            target.last_output_at = now
        else:
            target.nested_call_id = event.tool_call_id
            target.nested_name = 'shell'
            target.nested_argument = command or target.nested_argument
            target.nested_is_shell = True
            target.line_count = 0
            target.last_line = ''
            target.pending_line = ''
            target.carriage_return = False
            target.last_output_at = now

    def _command_output(self, event: CommandOutputEvent) -> None:
        target = self._resolve_shell_target(event.tool_call_id)
        if target is not None:
            _feed_shell_output(target, event.text, now=self.clock())

    def _command_finished(self, event: CommandFinishedEvent) -> None:
        target = self._resolve_shell_target(event.tool_call_id)
        if target is not None and target.pending_line:
            if cleaned := _clip(target.pending_line, _MAX_TAIL_CHARS):
                target.last_line = cleaned
            target.pending_line = ''

    def _format_row(self, call: LiveToolCall, *, glyph: str, now: float) -> str:
        accent, info, muted = theme.sgr(theme.ACCENT), theme.sgr(theme.INFO), theme.sgr(theme.MUTED)
        elapsed = format_duration(max(0.0, now - call.started_at))
        head = f'{accent}{glyph} {info}{call.tool_name}'
        if call.argument and not call.nested_name:
            head += f' {muted}{call.argument}'
        details = [elapsed]
        if call.nested_name:
            nested = f'{call.nested_name} {call.nested_argument}'.rstrip()
            details.append(nested)
        if call.is_shell or call.nested_is_shell:
            if status := _shell_status(call, now=now, quiet_after=self.quiet_after):
                details.append(status)
        return f'{head} {muted}· {" · ".join(details)}\x1b[0m'

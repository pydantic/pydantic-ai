"""Event-fed foreground tool-call details for Pax's live panel: output tail, nested calls, and quiet-for."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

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
from pydantic_ai_pax.ui.rendering.tool_output import ShellLineBuffer, one_line, strip_sgr, terminal_text

QUIET_AFTER = 15.0
"""Seconds without shell output before the live row replaces the tail with a `quiet <duration>` signal."""
_MAX_TAIL_CHARS = 160
"""Maximum characters kept per in-memory tail line."""
_MAX_ARG_CHARS = 60
"""Maximum characters shown for a call's inline argument preview."""


@dataclass
class ToolCallActivity:
    """In-flight per-call activity details attached to a foreground tool row rendered by `Tasks.rows`."""

    argument: str = ''
    has_command: bool = False
    nested_name: str = ''
    nested_argument: str = ''
    nested_call_id: str | None = None
    line_count: int = 0
    last_line: str = ''
    lines: ShellLineBuffer = field(default_factory=ShellLineBuffer)
    last_output_at: float | None = None

    def reset_shell(self, *, now: float | None = None) -> None:
        self.line_count = 0
        self.last_line = ''
        self.lines = ShellLineBuffer()
        self.last_output_at = now


def _clip(text: str, limit: int) -> str:
    clean = ' '.join(terminal_text(strip_sgr(text), keep='').split())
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


def _feed_shell_output(call: ToolCallActivity, text: str, *, now: float) -> None:
    """Update a call's in-memory output tail and line count from a masked `CommandOutputEvent` chunk."""
    if not text:
        return
    call.has_command = True
    call.last_output_at = now

    def on_line(line: str) -> None:
        call.line_count += 1
        if cleaned := _clip(line, _MAX_TAIL_CHARS):
            call.last_line = cleaned

    call.lines.feed(strip_sgr(text), max_line=_MAX_TAIL_CHARS + 1, on_line=on_line)


def _shell_status(call: ToolCallActivity, *, now: float, quiet_after: float) -> str:
    """The live tail line (preferring an active partial/CR line) or `quiet <duration>` plus line count."""
    parts: list[str] = []
    if call.last_output_at is not None and (quiet := now - call.last_output_at) >= quiet_after:
        parts.append(f'quiet {format_duration(quiet)}')
    else:
        tail = _clip(call.lines.pending, _MAX_TAIL_CHARS) or call.last_line
        if tail:
            parts.append(tail)
    if call.line_count:
        noun = 'line' if call.line_count == 1 else 'lines'
        parts.append(f'{call.line_count:,} {noun}')
    return ' · '.join(parts)


class ToolActivityTracker:
    """Event-fed store of per-call arguments, nested calls, and shell tails keyed by `call_id`."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        quiet_after: float = QUIET_AFTER,
    ) -> None:
        self.clock = clock
        self.quiet_after = quiet_after
        self._calls: dict[str, ToolCallActivity] = {}

    def observe(self, event: AgentStreamEvent) -> None:
        """Update per-call activity details from a turn's stream event."""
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
        """Drop all per-call details once a turn ends or is cancelled."""
        self._calls.clear()

    def format_foreground_row(
        self,
        call_id: str,
        tool_name: str,
        *,
        glyph: str,
        elapsed: float,
        now: float,
        inline_hint: bool = False,
    ) -> str:
        """Format one ready foreground tool call's live-panel row using elapsed time from `Tasks`."""
        activity = self._calls.get(call_id)
        accent, info, muted = theme.sgr(theme.ACCENT), theme.sgr(theme.INFO), theme.sgr(theme.MUTED)
        head = f'{accent}{glyph} {info}{terminal_text(tool_name, keep="")}'
        if activity is not None and activity.argument and not activity.nested_name:
            head += f' {muted}{activity.argument}'
        details = [format_duration(max(0.0, elapsed))]
        if activity is not None:
            if activity.nested_name:
                nested = f'{activity.nested_name} {activity.nested_argument}'.rstrip()
                details.append(nested)
            if activity.has_command:
                if status := _shell_status(activity, now=now, quiet_after=self.quiet_after):
                    details.append(status)
        row = f'{head} {muted}· {" · ".join(details)}'
        if inline_hint:
            row += f' · {accent}Ctrl+B{muted} background'
        return row + '\x1b[0m'

    def _start_call(self, event: FunctionToolCallEvent) -> None:
        entry = self._calls.setdefault(event.part.tool_call_id, ToolCallActivity())
        if preview := _argument_preview(event):
            entry.argument = preview

    def _start_nested(self, event: SandboxCallStartedEvent) -> None:
        parent_id = event.call.tool_call_id.rpartition('__')[0]
        if not parent_id:
            return
        # Retain early nested state even if the parent's `FunctionToolCallEvent` arrives later.
        parent = self._calls.setdefault(parent_id, ToolCallActivity())
        parent.nested_call_id = event.call.tool_call_id
        parent.nested_name = one_line(event.call.tool_name)
        parent.nested_argument = _argument_preview(FunctionToolCallEvent(event.call))
        parent.has_command = False
        parent.reset_shell()

    def _finish_nested(self, event: SandboxCallFinishedEvent) -> None:
        parent_id = event.result.tool_call_id.rpartition('__')[0]
        parent = self._calls.get(parent_id)
        if parent is None or parent.nested_call_id != event.result.tool_call_id:
            return
        parent.nested_call_id = None
        parent.nested_name = ''
        parent.nested_argument = ''
        parent.has_command = False
        parent.reset_shell()

    def _resolve_shell_target(self, tool_call_id: str | None) -> ToolCallActivity | None:
        if tool_call_id is not None:
            if (direct := self._calls.get(tool_call_id)) is not None:
                return direct
            if parent_id := tool_call_id.rpartition('__')[0]:
                return self._calls.get(parent_id)
            return None
        command_calls = [call for call in self._calls.values() if call.has_command]
        if len(command_calls) == 1:
            return command_calls[0]
        return next(iter(self._calls.values())) if len(self._calls) == 1 else None

    def _command_started(self, event: CommandStartedEvent) -> None:
        now = self.clock()
        command = _first_non_empty(event.command)
        call_id = event.tool_call_id
        if call_id is None:
            if (target := self._resolve_shell_target(None)) is not None:
                target.has_command = True
                target.argument = command or target.argument
                target.reset_shell(now=now)
            return
        if parent_id := call_id.rpartition('__')[0]:
            parent = self._calls.setdefault(parent_id, ToolCallActivity())
            parent.nested_call_id = call_id
            parent.nested_name = parent.nested_name or 'shell'
            parent.nested_argument = command or parent.nested_argument
            parent.has_command = True
            parent.reset_shell(now=now)
            return
        target = self._calls.setdefault(call_id, ToolCallActivity())
        target.has_command = True
        target.argument = command or target.argument
        target.reset_shell(now=now)

    def _command_output(self, event: CommandOutputEvent) -> None:
        if (target := self._resolve_shell_target(event.tool_call_id)) is not None:
            _feed_shell_output(target, event.text, now=self.clock())

    def _command_finished(self, event: CommandFinishedEvent) -> None:
        if (target := self._resolve_shell_target(event.tool_call_id)) is not None and target.lines.pending:
            if cleaned := _clip(target.lines.pending, _MAX_TAIL_CHARS):
                target.last_line = cleaned
            target.lines.pending = ''

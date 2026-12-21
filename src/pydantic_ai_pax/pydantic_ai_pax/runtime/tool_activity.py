"""Event-fed foreground tool-call details for Pax's live panel: output tail, nested calls, and quiet-for."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic_ai import AgentStreamEvent, FunctionToolCallEvent, FunctionToolResultEvent, ToolCallPart
from pydantic_ai_harness.shell import (
    CommandFinishedEvent,
    CommandOutputEvent,
    CommandProgressEvent,
    CommandStartedEvent,
)
from pydantic_ai_pax.runtime.eager_timing import NESTED_CALL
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

    name: str = ''
    argument: str = ''
    has_command: bool = False
    nested: dict[str, ToolCallActivity] = field(default_factory=dict['str', 'ToolCallActivity'])
    line_count: int = 0
    last_line: str = ''
    lines: ShellLineBuffer = field(default_factory=ShellLineBuffer)
    last_output_at: float | None = None
    paused: bool = False
    """Whether the harness stopped streaming the output, so only `CommandProgressEvent`s say the log still grows."""

    def reset_shell(self, *, now: float | None = None) -> None:
        self.line_count = 0
        self.paused = False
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


def _argument_preview(part: ToolCallPart) -> str:
    """The first line of the call's first non-blank string argument, in the order the model sent them."""
    for value in part.args_as_dict().values():
        if isinstance(value, str) and (preview := _first_non_empty(value)):
            return preview
    return ''


def _parent_id(tool_call_id: str) -> str | None:
    """The `run_code` call a nested `parent__N` call belongs to, as the web UI reads it; `None` for a top-level call."""
    return nested.group('parent') if (nested := NESTED_CALL.fullmatch(tool_call_id)) else None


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
    """The live tail line (preferring an active partial/CR line), `output paused` or `quiet <duration>`, and line count."""
    parts: list[str] = []
    if call.last_output_at is not None and (quiet := now - call.last_output_at) >= quiet_after:
        parts.append(f'quiet {format_duration(quiet)}')
    elif call.paused:
        parts.append('output paused')
    else:
        tail = _clip(call.lines.pending, _MAX_TAIL_CHARS) or call.last_line
        if tail:
            parts.append(tail)
    if call.line_count:
        noun = 'line' if call.line_count == 1 else 'lines'
        parts.append(f'{call.line_count:,}{"+" if call.paused else ""} {noun}')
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
            case CommandProgressEvent():
                self._command_progress(event)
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
        active_nested = next(reversed(activity.nested.values())) if activity is not None and activity.nested else None
        accent, info, muted = theme.sgr(theme.ACCENT), theme.sgr(theme.INFO), theme.sgr(theme.MUTED)
        head = f'{accent}{glyph} {info}{terminal_text(tool_name, keep="")}'
        if activity is not None and activity.argument and active_nested is None:
            head += f' {muted}{activity.argument}'
        details = [format_duration(max(0.0, elapsed))]
        # Before the variable-length parts, so truncating a narrow row only cuts the tail.
        if inline_hint:
            details.append(f'{accent}Ctrl+B{muted} background')
        if active_nested is not None:
            details.append(f'{active_nested.name} {active_nested.argument}'.rstrip())
            if active_nested.has_command and (
                status := _shell_status(active_nested, now=now, quiet_after=self.quiet_after)
            ):
                details.append(status)
        elif activity is not None and activity.has_command:
            if status := _shell_status(activity, now=now, quiet_after=self.quiet_after):
                details.append(status)
        return f'{head} {muted}· {" · ".join(details)}\x1b[0m'

    def _start_call(self, event: FunctionToolCallEvent) -> None:
        entry = self._calls.setdefault(event.part.tool_call_id, ToolCallActivity())
        if preview := _argument_preview(event.part):
            entry.argument = preview

    def _start_nested(self, event: SandboxCallStartedEvent) -> None:
        if (parent_id := _parent_id(event.call.tool_call_id)) is None:
            return
        # Retain early nested state even if the parent's `FunctionToolCallEvent` arrives later.
        parent = self._calls.setdefault(parent_id, ToolCallActivity())
        parent.nested[event.call.tool_call_id] = ToolCallActivity(
            name=one_line(event.call.tool_name),
            argument=_argument_preview(event.call),
        )

    def _finish_nested(self, event: SandboxCallFinishedEvent) -> None:
        parent_id = _parent_id(event.result.tool_call_id)
        if parent_id is not None and (parent := self._calls.get(parent_id)) is not None:
            parent.nested.pop(event.result.tool_call_id, None)

    def _resolve_shell_target(self, tool_call_id: str | None) -> ToolCallActivity | None:
        if tool_call_id is not None:
            if (direct := self._calls.get(tool_call_id)) is not None:
                return direct
            if (parent_id := _parent_id(tool_call_id)) and (parent := self._calls.get(parent_id)) is not None:
                return parent.nested.get(tool_call_id)
            return None
        command_calls = [call for call in self._calls.values() if call.has_command]
        if len(command_calls) == 1:
            return command_calls[0]
        return next(iter(self._calls.values())) if len(self._calls) == 1 else None

    def _command_started(self, event: CommandStartedEvent) -> None:
        now = self.clock()
        command = _first_non_empty(event.command)
        call_id = event.tool_call_id
        target = self._resolve_shell_target(call_id)
        if target is None:
            if call_id is None:
                return
            if parent_id := _parent_id(call_id):
                parent = self._calls.setdefault(parent_id, ToolCallActivity())
                target = parent.nested.setdefault(call_id, ToolCallActivity(name='shell'))
            else:
                target = self._calls.setdefault(call_id, ToolCallActivity())
        target.has_command = True
        target.argument = command or target.argument
        target.reset_shell(now=now)

    def _command_output(self, event: CommandOutputEvent) -> None:
        if (target := self._resolve_shell_target(event.tool_call_id)) is not None:
            _feed_shell_output(target, event.text, now=self.clock())

    def _command_progress(self, event: CommandProgressEvent) -> None:
        if (target := self._resolve_shell_target(event.tool_call_id)) is not None:
            target.paused = True
            target.last_output_at = self.clock()

    def _command_finished(self, event: CommandFinishedEvent) -> None:
        target = self._resolve_shell_target(event.tool_call_id)
        if target is None:
            return
        flushed = False
        if target.lines.pending:
            if cleaned := _clip(target.lines.pending, _MAX_TAIL_CHARS):
                target.last_line = cleaned
            target.lines.pending = ''
            flushed = True
        if event.line_count:
            target.line_count = event.line_count
            target.paused = False
        elif flushed:
            target.line_count += 1

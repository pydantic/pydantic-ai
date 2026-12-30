"""Show a restored conversation the way its turns streamed, without running any tool again."""

from collections.abc import Sequence
from contextlib import nullcontext

from rich.console import Console
from rich.text import Text

from pydantic_ai import FunctionToolCallEvent, FunctionToolResultEvent, PartEndEvent, PartStartEvent
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryFeedbackPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai_harness.background_tools import BackgroundToolResultPart
from pydantic_ai_harness.peers import PeerMessagePart
from pydantic_ai_harness.sub_agents import TaskOutputPart
from pydantic_ai_pax.runtime.imported_history import is_typed_prompt
from pydantic_ai_pax.runtime.monty_cells import MontyCellPart
from pydantic_ai_pax.runtime.shell_parts import ShellOutputPart
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.compaction import is_effective_compaction
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer, peer_message_row, print_prompt
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

RESUMED_TURNS = 10
"""How many of the latest prompts `/resume` shows; the model still receives the whole history."""


def turn_starts(messages: Sequence[ModelMessage]) -> list[int]:
    """Indexes of the requests that start a turn: a user prompt, not a tool result or a steer in a seen run."""
    starts: list[int] = []
    seen_runs: set[str] = set()
    for index, message in enumerate(messages):
        if not isinstance(message, ModelRequest) or (message.run_id is not None and message.run_id in seen_runs):
            continue
        if message.run_id is not None:
            seen_runs.add(message.run_id)
        if any(is_typed_prompt(part) for part in message.parts) and not any(
            isinstance(part, (ToolReturnPart, RetryFeedbackPart)) for part in message.parts
        ):
            starts.append(index)
    return starts


def prompt_text(part: UserPromptPart) -> str:
    """The prompt as the editor echoed it, with a marker for each attachment."""
    content = [part.content] if isinstance(part.content, str) else part.content
    return '\n'.join(item if isinstance(item, str) else '[attachment]' for item in content)


async def render_history(
    messages: Sequence[ModelMessage], *, console: Console, renderer: StreamRenderer, turns: int = RESUMED_TURNS
) -> None:
    """Print the last `turns` prompts, answers, and tool calls through the renderer a live turn uses.

    Tool output that only streamed (shell previews, diffs) is not saved, so a tool shows its call header.
    """
    surface = console.file if isinstance(console.file, PromptSurface) else None
    # Hold a live PromptSurface until finish() ends each MarkdownBlock; otherwise a released compact
    # surface prints and marks a block printed on PartStartEvent before PartEndEvent flushes its text.
    with surface.held(leave_screen=False) if surface is not None else nullcontext():
        starts = turn_starts(messages)
        hidden = max(len(starts) - turns, 0)
        if hidden:
            messages = messages[starts[hidden] :]
            console.print(
                f'{hidden} earlier turn{"s" if hidden > 1 else ""} not shown; the model still has them.',
                style=theme.color(theme.MUTED),
            )
            console.print()
        handoffs = background_handoffs(messages)
        seen_runs: set[str] = set()
        for message in messages:
            # A prompt in a run already shown was a steer, which the transcript never echoed.
            steered = message.run_id in seen_runs
            if message.run_id is not None:
                seen_runs.add(message.run_id)
            if isinstance(message, ModelRequest):
                await _render_request(message, steered=steered, handoffs=handoffs, console=console, renderer=renderer)
                continue
            await _render_response(message, renderer=renderer)
        await renderer.finish()
    if surface is not None:
        surface.refresh()


def background_handoffs(messages: Sequence[ModelMessage]) -> set[int]:
    """The `id()`s of the tool returns a later background result answers: the receipts of background calls.

    A result answers the earliest unanswered successful return of the same tool and call id, so a call that reuses the
    id before the result arrives keeps its own row. This covers every background call, whether Ctrl+B or a
    `BackgroundTools` selector put it there, since their receipts read the same.
    """
    unanswered: dict[tuple[str, str], list[ToolReturnPart]] = {}
    handoffs: set[int] = set()
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.outcome == 'success':
                unanswered.setdefault((part.tool_call_id, part.tool_name), []).append(part)
            elif isinstance(part, BackgroundToolResultPart) and (
                receipts := unanswered.get((part.tool_call_id, part.tool_name))
            ):
                handoffs.add(id(receipts.pop(0)))
    return handoffs


async def _render_request(
    request: ModelRequest, *, steered: bool, handoffs: set[int], console: Console, renderer: StreamRenderer
) -> None:
    """Echo `request`'s typed prompts, unless it is a steer, and show its peer messages and tool results."""
    for part in request.parts:
        match part:
            case UserPromptPart() if is_typed_prompt(part) and not steered:
                await renderer.finish()
                renderer.task_reports.close()
                print_prompt(console, prompt_text(part))
            case CompactionPart() if is_effective_compaction(part):
                await renderer.render_compaction_part(part)
            case PeerMessagePart():
                await renderer.print_renderable(peer_message_row(part))
            case TaskOutputPart():
                await renderer.render_task_report(part)
            case ToolReturnPart():
                if id(part) in handoffs:
                    renderer.replay_background_handoff(part.tool_call_id)
                await renderer.on_stream_event(FunctionToolResultEvent(part))
            case BackgroundToolResultPart():
                await renderer.render_background_completion(part)
            case ShellOutputPart() | MontyCellPart():
                await renderer.finish()
                if isinstance(part, ShellOutputPart):
                    console.print(Text.assemble(('$ ', theme.color(theme.ACCENT)), part.command))
                console.print(terminal_text(part.content), markup=False, highlight=False)
            case _:
                pass


async def _render_response(response: ModelResponse, *, renderer: StreamRenderer) -> None:
    """Show `response`'s text, thinking, and tool calls, native ones included, as their parts streamed."""
    for index, part in enumerate(response.parts):
        match part:
            case TextPart() | ThinkingPart() | NativeToolCallPart() | NativeToolReturnPart():
                await renderer.on_stream_event(PartStartEvent(index=index, part=part))
                await renderer.on_stream_event(PartEndEvent(index=index, part=part))
            case ToolCallPart():
                await renderer.on_stream_event(FunctionToolCallEvent(part))
            case CompactionPart() if is_effective_compaction(part):
                await renderer.render_compaction_part(part)
            case _:
                pass

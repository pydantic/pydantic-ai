"""Choose a point in the conversation to fork into a new independent session."""

from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import TypeVar

from termflow.tui import MenuBuilder, MenuItem
from termflow.tui.menu import Menu

from pydantic_ai.messages import CompactionPart, ModelMessage
from pydantic_ai_pax.runtime.rewind import ForkPoint, fork_points
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.ui.menus.dialogs import preview_width, wrap
from pydantic_ai_pax.ui.menus.field_menu import TERMINAL, Runners
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.ui.menus.slash_search import slash_search
from pydantic_ai_pax.ui.rendering.rendering import markdown_style
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')

_PREVIEW_CHARS = 180


def build_fork_menu(messages: Sequence[ModelMessage]) -> Menu:
    """Offer the `fork_points` of `messages`, newest first, with `/`-to-search."""
    items = [
        MenuItem(
            _point_label(point, messages),
            value=point,
            disabled=bool(point.reason),
            description=point.reason,
        )
        for point in reversed(fork_points(messages))
    ]
    builder = (
        MenuBuilder('Fork conversation')
        .style(markdown_style())
        .items(items or [MenuItem('No turns to fork yet.', disabled=True)])
        .preview(partial(_preview, total_messages=len(messages)))
    )
    return slash_search(builder, footer='Enter fork - Esc cancel', key_source=menu_key)


def _point_label(point: ForkPoint, messages: Sequence[ModelMessage]) -> str:
    if point.turn > 0:
        summary = ' '.join(terminal_text(point.prompt).split()) or '[attachment]'
        base = f'{point.turn}. {summary}'
        if point.reason:
            return f'{base} ({point.reason})'
        return f'{base} (current)' if point.current else base
    if point.current:
        return 'Current conversation'
    compacted = any(
        isinstance(part, CompactionPart) for message in messages[: point.message_count] for part in message.parts
    )
    base = 'Compacted history' if compacted else 'Earlier history'
    return f'{base} ({point.reason})' if point.reason else base


def _snippet(text: str, *, width: int) -> str:
    clean = terminal_text(text).strip()
    if len(clean) > _PREVIEW_CHARS:
        clean = clean[: _PREVIEW_CHARS - 3].rstrip() + '...'
    return '\n'.join(wrap(clean, width))


def _count_label(count: int) -> str:
    return '1 message' if count == 1 else f'{count} messages'


def _preview(item: MenuItem, *, total_messages: int) -> str:
    if not isinstance(item.value, ForkPoint):
        return 'No turns in the retained history yet.'
    point = item.value
    width = max(20, preview_width())
    if item.disabled:
        lines = [f'Cannot fork here:\n{item.description}.']
    elif point.current:
        lines = [
            f'Fork into a new session with the full\nconversation ({_count_label(point.message_count)}).',
            'The current session stays unchanged\nand resumable with /resume.',
        ]
    else:
        where = f'after turn {point.turn}' if point.turn > 0 else 'keeping earlier history'
        lines = [
            f'Fork into a new session {where}\n(keeps {point.message_count} of {total_messages} messages).',
            'The current session stays unchanged\nand resumable with /resume.',
            'Files and tool side effects\nare NOT undone.',
        ]
    if prompt := _snippet(point.prompt, width=width):
        lines.append(f'Prompt:\n{prompt}')
    if response := _snippet(point.response, width=width):
        lines.append(f'Response:\n{response}')
    return '\n\n'.join(lines)


async def fork_conversation(
    session: Session[DepsT, OutputT],
    *,
    runners: Runners = TERMINAL,
    before_fork: Callable[[], Awaitable[None]] | None = None,
) -> str:
    """Pick a fork point, save an independent session up to it, and switch to the new session.

    `before_fork` is awaited once a point is picked. Messages it saves are in the original, and in a full fork.
    """
    if session.conversations is None:
        raise ValueError('Session persistence is not configured')
    messages = session.messages
    if not messages:
        return 'Nothing to fork yet. Send a prompt first, or use /fork [$model] PROMPT to run in the background.'
    result = await run_worker(lambda: runners.run_list(build_fork_menu(messages)))
    if result.cancelled or result.item is None or not isinstance(result.item.value, ForkPoint):
        return 'No changes.'
    point = result.item.value
    if before_fork is not None:
        await before_fork()
        messages = session.messages
    original = session.summary
    count = len(messages) if point.current else point.message_count
    forked = await session.fork(message_count=count, title_suffix=' (fork)')
    if point.current:
        detail = f'({_count_label(count)})'
    elif point.turn > 0:
        detail = f'after turn {point.turn} ({point.message_count} of {len(messages)} messages)'
    else:
        detail = f'({point.message_count} of {len(messages)} messages)'
    parts = [f'Forked into {forked.id} {detail}.']
    if original.revision:
        parts.append(f'Return to the original with /resume {original.id}.')
    if not point.current:
        parts.append('Files and tool side effects were not undone.')
    return ' '.join(parts)

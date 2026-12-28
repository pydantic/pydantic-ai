"""Ctrl+B picker when multiple foreground tasks or tool calls can move to the background."""

from collections.abc import Sequence
from functools import partial

from termflow.tui import MenuBuilder, MenuItem
from termflow.tui.menu import Menu

from pydantic_ai_pax.runtime.tasks import BackgroundCandidate, Tasks
from pydantic_ai_pax.ui.menus.field_menu import TERMINAL, Runners
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.ui.menus.slash_search import slash_search
from pydantic_ai_pax.ui.rendering.rendering import markdown_style
from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text

BACKGROUND_ALL = '__background_all__'


def build_background_menu(candidates: Sequence[BackgroundCandidate]) -> Menu:
    """List each eligible foreground task and tool call plus an option to background all of them."""
    items = [MenuItem(terminal_plain_text(candidate.label), value=candidate) for candidate in candidates]
    items.append(MenuItem(f'Background all ({len(candidates)})', value=BACKGROUND_ALL))
    all_preview = 'Move all eligible foreground items to the background:\n' + '\n'.join(
        f'- {candidate.label}' for candidate in candidates
    )

    def preview(item: MenuItem) -> str:
        if isinstance(item.value, BackgroundCandidate):
            return terminal_plain_text(item.value.detail)
        return terminal_plain_text(all_preview)

    builder = MenuBuilder('Move to background').style(markdown_style()).items(items).preview(preview)
    return slash_search(builder, footer='Enter background - Esc close', key_source=menu_key)


def _choose(candidates: Sequence[BackgroundCandidate], runners: Runners) -> BackgroundCandidate | str | None:
    result = runners.run_list(build_background_menu(candidates))
    if result.cancelled or result.item is None:
        return None
    value = result.item.value
    if isinstance(value, BackgroundCandidate) or value == BACKGROUND_ALL:
        return value
    # Only `BackgroundCandidate` and `BACKGROUND_ALL` are added as menu items.
    return None  # pragma: no cover


async def open_background_picker(tasks: Tasks, *, runners: Runners = TERMINAL) -> str:
    """Let the user choose which foreground task or tool call to background, or all of them."""
    candidates = tasks.background_candidates()
    if not candidates:
        return 'No foreground tasks. /tasks opens the task inspector.'
    if len(candidates) == 1:
        return tasks.background_candidate(candidates[0])
    choice = await run_worker(partial(_choose, candidates, runners))
    if choice is None:
        return ''
    if choice == BACKGROUND_ALL:
        return tasks.background_all(candidates)
    assert isinstance(choice, BackgroundCandidate)
    return tasks.background_candidate(choice)

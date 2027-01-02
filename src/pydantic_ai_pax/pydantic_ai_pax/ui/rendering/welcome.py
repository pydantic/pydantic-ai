"""The banner, version, and hints a fresh launch and `/clear` show."""

from rich.console import Console

from pydantic_ai import _version_check
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.runtime.worktrees import Worktree
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.branding import print_banner
from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text, terminal_text


def print_welcome(project: ProjectSettings, console: Console, *, worktree: Worktree | None = None) -> None:
    """The banner, version, and hints a fresh launch shows, which `/clear` returns to without the worktree notice."""
    console.print()
    print_banner(console)
    console.print(f'pydantic-ai-pax {installed().label}', style=theme.color(theme.MUTED))
    if _version_check.announce():
        # Pax hides Pydantic AI's own banner, so its first launch announces the shared version check instead.
        console.print(_version_check.ANNOUNCEMENT, style=theme.color(theme.MUTED), markup=False, highlight=False)
    if worktree is not None:
        # Soft wrap keeps the path copyable: hard wrapping would break it with newlines.
        console.print(
            terminal_plain_text(worktree.notice),
            style=theme.color(theme.MUTED),
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
    console.print(
        '/new starts a session; /resume restores one; /input sets up keys; /exit quits. Esc or Ctrl+C interrupts a turn.',
        style=theme.color(theme.MUTED),
    )
    _report_project(project, console)
    # Sets the first prompt off from the welcome, as each later prompt is set off from the reply before it.
    console.print()


def _report_project(project: ProjectSettings, console: Console) -> None:
    if project.path is None:
        return
    console.print(
        f'Project settings: {terminal_text(str(project.path), keep="")}', style=theme.color(theme.MUTED), markup=False
    )
    if project.unknown:
        names = terminal_text(', '.join(project.unknown), keep='')
        console.print(f'Ignoring unknown settings: {names}', style=theme.color(theme.WARNING), markup=False)
    for notice in project.notices:
        console.print(notice, style=theme.color(theme.WARNING), markup=False)

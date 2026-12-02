"""Apply saved settings to the live session, never to a turn that is already running."""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import Generic, TypeVar

from rich.console import Console

from pydantic_ai.usage import UsageLimits
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.ui.rendering import theme

DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')
_SESSION_KEYS = ('model', 'run.tool_retries', 'run.request_limit', 'run.instructions', 'repo_context.global_files')


class SessionSettings(Generic[DepsT, OutputT]):
    """`CommandContext.apply_setting` for the shell.

    A menu opened mid-turn saves its changes at once, but the running turn has
    already captured its model and limits, and still reads some of them from the
    session until it ends. Session changes made during a turn wait for it to end.
    """

    def __init__(self, *, session: Session[DepsT, OutputT], console: Console, settings: Settings) -> None:
        """Remember the theme in effect, so an unchanged theme is not repainted."""
        self.session = session
        self.console = console
        self._theme = settings.theme
        self._turn = False
        self._pending: dict[str, Settings] = {}

    def __call__(self, key: str, updated: Settings) -> None:
        """Apply `key` from `updated`, or hold a session change until the running turn ends."""
        if key in _SESSION_KEYS and self._turn:
            self._pending[key] = updated
        elif key in _SESSION_KEYS:
            self._apply(key, updated)
        elif key == 'display.theme' and self.console.is_terminal and self._theme != updated.theme:
            theme.apply(updated.theme, output=self.console.file)
        self._theme = updated.theme

    @contextmanager
    def turn(self) -> Generator[None]:
        """Hold session changes for the length of one turn, then apply the latest of each."""
        self._turn = True
        try:
            yield
        finally:
            self._turn = False
            pending, self._pending = self._pending, {}
            for key, updated in pending.items():
                self._apply(key, updated)

    def _apply(self, key: str, updated: Settings) -> None:
        if key == 'model':
            self.session.model = updated.model
            self.session.model_chosen = 'model' in updated.model_fields_set
        elif key == 'run.tool_retries':
            self.session.tool_retries = updated.tool_retries
        elif key == 'run.instructions':
            self.session.instructions = updated.instructions
        elif key == 'repo_context.global_files':
            self.session.global_instruction_files = tuple(updated.repo_context_global_files)
        else:
            self.session.usage_limits = replace(
                self.session.usage_limits or UsageLimits(), request_limit=updated.request_limit
            )

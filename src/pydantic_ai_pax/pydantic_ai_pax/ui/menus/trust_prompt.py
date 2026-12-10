"""The compact inline question the shell asks the first time it starts in a folder: `Trust <folder>? Yes / No`."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from rich.cells import cell_len
from rich.console import Console
from termflow.tui.layout import truncate
from termflow.tui.terminal import raw_mode

from pydantic_ai_pax.ui.menus.menu_worker import run_worker
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptOutput
from pydantic_ai_pax.ui.prompt.question_input import Paste, QuestionKey, TranscriptKey, question_input
from pydantic_ai_pax.ui.rendering import theme

# Retained for 0.x API compatibility; the trimmed inline prompt renders Yes / No directly.
TRUST = 'Yes, I trust this folder'
DISTRUST = 'No, keep it untrusted'


def _choice(label: str, *, selected: bool) -> str:
    if selected:
        return f'{theme.sgr(theme.ACCENT, bold=True)}\x1b[4m{label}\x1b[0m'
    return f'{theme.sgr(theme.MUTED)}{label}\x1b[0m'


@dataclass(kw_only=True)
class TrustPrompt:
    """Inline trust prompt: one question with Yes / No, and a dim row for each line of detail."""

    target: str
    """Folder path shown in the question, abbreviated and sanitized for the terminal."""
    detail: str
    """Dim lines below the question summarizing what answering No leaves untrusted, one row each."""
    trusted: bool = False
    """Highlighted choice; defaults to `No`."""

    def choose(self, key: str | Paste) -> bool | None:
        """Apply a key; return the decision when submitted, or `None` while still choosing."""
        if isinstance(key, Paste):
            return None
        if key in ('left', 'right', 'up', 'down', 'tab', 'backtab'):
            self.trusted = not self.trusted
            return None
        if key == 'enter':
            return self.trusted
        lower = key.lower()
        if lower in ('y', '1'):
            self.trusted = True
            return True
        if lower in ('n', '2'):
            self.trusted = False
            return False
        return None

    def frame(self, *, width: int) -> tuple[str, ...]:
        """Render the question row and a dim row for each line of the detail, each clipped to `width` cells.

        A line of its own is never clipped by the one before it, so a notice such as the `.env` warning stays visible.
        """
        shown = self.target
        budget = max(1, width - len('Trust ? Yes / No'))
        if cell_len(shown) > budget:
            if budget <= 1:
                shown = '…'
            else:
                tail = shown
                while cell_len(tail) > budget - 1:
                    tail = tail[1:]
                shown = f'…{tail}'
        yes = _choice('Yes', selected=self.trusted)
        no = _choice('No', selected=not self.trusted)
        question = truncate(f'\x1b[1mTrust {shown}?\x1b[0m {yes}{theme.sgr(theme.MUTED)} / \x1b[0m{no}', width)
        details = tuple(truncate(f'{theme.sgr(theme.MUTED)}{line}\x1b[0m', width) for line in self.detail.splitlines())
        return (question, *details)

    def run(self, *, console: Console, key_source: Callable[[], QuestionKey]) -> bool | None:
        """Paint the inline prompt on a temporary `PromptSurface` and erase it cleanly once answered."""
        output = console.file.output if isinstance(console.file, TranscriptOutput) else console.file
        surface = PromptSurface(output=output, size=lambda: console.size)
        try:
            with raw_mode():
                while True:
                    surface.paint(self.frame(width=console.width), select_pinned=True)
                    key = key_source()
                    if isinstance(key, TranscriptKey):
                        surface.transcript_key(key.key, key.data)
                        continue
                    if key in ('escape', 'ctrl-c'):
                        return None
                    if (result := self.choose(key)) is not None:
                        return result
        finally:
            surface.restore()


async def ask_trust(details: str, *, console: Console, target: str = 'this folder') -> bool | None:
    """Ask whether you trust `target`, with a dim row for each line of `details`; `None` when dismissed with Esc or Ctrl+C."""
    prompt = TrustPrompt(target=target, detail=details)
    with question_input() as key_source:
        return await run_worker(partial(prompt.run, console=console, key_source=key_source), inline=True)

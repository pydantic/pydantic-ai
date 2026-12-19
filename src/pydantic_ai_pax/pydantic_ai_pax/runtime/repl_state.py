"""The `run_code` REPL state saved beside each conversation, so a session keeps its sandbox between prompts.

Harness `CodeMode` starts every agent run with a fresh REPL, and each prompt is a run. `ReplStates`
is the `CodeModeReplStore` Pax gives it: harness's `FileReplStore` in a `sessions.repl` directory
beside `sessions.db`, so `/resume` and `--session-id` bring the REPL back with the history. Forks get
their own copy and deleting a session removes its file.

Only the session's own run keeps its REPL. A delegated sub-agent runs under another conversation
ID, a random one when it is one-shot, so its REPL stays with that run rather than leaving a file
behind for every delegation.
"""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic_ai import RunContext
from pydantic_ai_harness.code_mode import FileReplStore


@dataclass(frozen=True, kw_only=True)
class ReplStates(FileReplStore):
    """REPL dumps in `directory`, one per conversation, for the conversation `session_id` names."""

    session_id: Callable[[], str | None]
    """The saved conversation running now; a run under any other conversation ID is not kept."""

    def keeps(self, ctx: RunContext[object]) -> bool:
        """Whether this run is the session's own, whose REPL is saved and restored."""
        conversation_id = ctx.conversation_id
        return (
            conversation_id is not None
            and conversation_id == self.session_id()
            and self.path(conversation_id) is not None
        )

    async def load(self, ctx: RunContext[object]) -> bytes | None:
        """The REPL saved for this session; an unreadable file raises, so the run starts fresh without saving over it."""
        return await super().load(ctx) if self.keeps(ctx) else None

    async def save(self, ctx: RunContext[object], state: bytes | None) -> None:
        """Replace this session's REPL, or forget it when `state` is `None` or too large to keep."""
        if self.keeps(ctx):
            await super().save(ctx, state)

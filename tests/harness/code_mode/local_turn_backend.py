"""A `TurnBackend` that runs each turn on a local Monty pool, as a sandbox that keeps its state off the agent's process."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic_monty import AsyncMonty

from pydantic_ai import RunContext
from pydantic_ai_harness.code_mode import MontyTurn, TurnRequest, run_monty_session_turn


@dataclass
class LocalBackend:
    """Checks a session out of a local pool for each turn, and records what it was asked."""

    requests: list[TurnRequest] = field(default_factory=list[TurnRequest])
    deps: list[object] = field(default_factory=list[object])
    reply: MontyTurn | None = None
    """What `run_turn` returns instead of running the turn."""
    error: Exception | None = None
    """What `run_turn` raises instead of running the turn."""

    async def run_turn(self, ctx: RunContext[Any], request: TurnRequest) -> MontyTurn:
        self.requests.append(request)
        self.deps.append(ctx.deps)
        if self.error is not None:
            raise self.error
        if self.reply is not None:
            return self.reply
        async with (
            AsyncMonty() as pool,
            pool.checkout(
                limits=request.limits,
                type_check=request.type_check_stubs is not None,
                type_check_stubs=request.type_check_stubs,
            ) as session,
        ):
            return await run_monty_session_turn(session, request, mount=None)

"""Choosing an agent's workspace outside a run, for a client that runs commands in it between runs.

Private for now: a terminal client's `!` lines are its one caller. Once a run exists, use its
[`workspace`][pydantic_ai.agent.AgentRun.workspace], or the result's after it.
"""

from __future__ import annotations as _annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from .agent import Agent
from .agent.abstract import AbstractAgent
from .agent.wrapper import WrapperAgent

if TYPE_CHECKING:
    from . import messages as _messages, models
    from .capabilities import AgentCapability
    from .workspaces import Workspace


async def select_workspace_outside_run(
    agent: AbstractAgent[Any, Any],
    *,
    deps: Any = None,
    message_history: Sequence[_messages.ModelMessage] | None = None,
    capabilities: Sequence[AgentCapability[Any]] | None = None,
    model: models.Model | models.KnownModelName | str | None = None,
    conversation_id: str | None = None,
    workspace: Literal['new'] | None = None,
) -> Workspace | None:
    """The workspace `agent` would run in with these arguments, chosen without a run; `None` when it has none.

    The run's own selection, without `for_run`, hooks or durability, raising `UserError` inside a durable
    container. It calls the agent's capability functions, as a run does. A plain `WrapperAgent` is looked through
    to the `Agent` it wraps. Any other agent, such as a durable engine's wrapper that chooses its workspace in its
    own runs, has none to offer. Pass the `conversation_id` the next run will get, as a run takes it over the
    history's, and `workspace='new'` when the next run asks for a fresh workspace, so the history's ref isn't offered.
    """
    inner = agent
    while type(inner) is WrapperAgent:
        inner = inner.wrapped
    if not isinstance(inner, Agent):
        return None
    return await inner._select_workspace_outside_run(  # pyright: ignore[reportPrivateUsage]
        deps=deps,
        message_history=message_history,
        capabilities=capabilities,
        model=model,
        conversation_id=conversation_id,
        workspace=workspace,
    )

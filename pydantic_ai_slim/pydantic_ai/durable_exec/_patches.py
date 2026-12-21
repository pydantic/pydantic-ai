"""Replay patches for code that changes what a durable run records.

Internal, not public API: it can change in any release. It's the entry point for Pydantic AI's own packages, like the
harness, that gate a change to the durable units a run records.
"""

from __future__ import annotations

import sys
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .._run_context import RunContext

__all__ = (
    'WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH',
    'clear_replay_patch_answers',
    'default_sleep_records_timer',
    'replay_patched',
    'stored_replay_patched',
)

WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH = 'pydantic_ai:wrapper_relays_lowered_instructions'
"""Patch ID marking durable histories in which a wrapper states the lowered capabilities inside what it wraps.

A wrapper below operator authority, not lowered by its own `with_authority`, once stated only its own block, leaving
out those of the lowered capabilities it wraps, such as a lowered container's children; a deferred one, such as a
wrapper over a deferred container, stated none of them, even once loaded. Resolving those blocks runs
their toolsets' `get_instructions`, such as an MCP server's, in durable units a history recorded before doesn't have,
so a run recorded before replays without them: see `replay_patched`. Asked only when a wrapper would relay them.
"""


def default_sleep_records_timer() -> bool:
    """Whether a default AnyIO sleep records a timer on the current event loop."""
    # The Temporal sandbox can expose workflow on the package without listing the submodule in sys.modules.
    if not hasattr(sys.modules.get('temporalio'), 'workflow'):
        return False
    from temporalio import workflow

    return workflow.in_workflow()


_REPLAY_PATCH_ANSWERS: ContextVar[dict[tuple[str, str], bool]] = ContextVar(
    'pydantic_ai.replay_patch_answers', default={}
)


def _patch_answer_key(ctx: RunContext[Any], patch_id: str) -> tuple[str, str]:
    return (ctx.run_id or f'ctx:{id(ctx)}', patch_id)


def clear_replay_patch_answers(ctx: RunContext[Any]) -> None:
    """Forget this run's patch answers, as it starts asking its own. Nested runs keep the outer run's."""
    run_key = ctx.run_id or f'ctx:{id(ctx)}'
    _REPLAY_PATCH_ANSWERS.set({key: answer for key, answer in _REPLAY_PATCH_ANSWERS.get().items() if key[0] != run_key})


def stored_replay_patched(ctx: RunContext[Any], patch_id: str) -> bool | None:
    """The answer `replay_patched` already recorded for `patch_id` in this run, or `None` if never asked.

    Lets code that must not probe mid-run — another step can start at that moment on DBOS — read the
    answer the run recorded when it asked at its start, and take the old path when it never asked.
    """
    return _REPLAY_PATCH_ANSWERS.get().get(_patch_answer_key(ctx, patch_id))


async def replay_patched(ctx: RunContext[Any], patch_id: str) -> bool:
    """Whether the run takes the code path a change identified by `patch_id` introduced.

    `False` only when the run's durable engine replays a run it recorded before the change, which must keep its old
    path so its replay finds its recorded results where it recorded them. `True` outside a durable run, inside a
    durable unit, and on engines that can't tell such a run apart. The first call for a `patch_id` must come at the
    same point of the run every time, and not race other durable units: see `BaseDurabilityCapability._patched`.
    """
    answer = await ctx.durability._patched(patch_id)  # pyright: ignore[reportPrivateUsage]
    _REPLAY_PATCH_ANSWERS.set({**_REPLAY_PATCH_ANSWERS.get(), _patch_answer_key(ctx, patch_id): answer})
    return answer

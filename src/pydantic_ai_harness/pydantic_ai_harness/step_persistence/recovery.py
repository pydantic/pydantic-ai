"""Recovery facts, not replay permission. External side effects require reconciliation."""

import logging
from dataclasses import dataclass

from ._messages import unreadable_reason
from ._store import StepStore
from ._types import ContinuableSnapshot, ToolEffectRecord


@dataclass(frozen=True, kw_only=True)
class RecoveryInspection:
    """The newest and settled frontiers, plus tool activity recorded for the run.

    A completed effect is not proof its normalized result reached a checkpoint.
    A failed effect is not proof nothing happened. No field here authorizes replay.
    """

    latest: ContinuableSnapshot | None
    settled: ContinuableSnapshot | None
    unresolved: tuple[ToolEffectRecord, ...]
    completed_tools: tuple[str, ...]
    failed_tools: tuple[str, ...]


async def inspect_recovery(*, store: StepStore, run_id: str) -> RecoveryInspection:
    """Read store facts without executing tools or rewriting history.

    A snapshot the store can't read, such as one holding a stored message that doesn't match its SHA-256 key,
    is logged and reported as `None`, so the tool facts are still returned. `continue_run` raises for it.
    """
    events = await store.list_events(run_id=run_id)
    snapshots: list[ContinuableSnapshot | None] = []
    for include_interrupted in (True, False):
        try:
            snapshots.append(await store.latest_snapshot(run_id=run_id, include_interrupted=include_interrupted))
        except ValueError as error:
            logging.getLogger(__name__).warning(
                'Could not read a snapshot of run %r: %s', run_id, unreadable_reason(error)
            )
            snapshots.append(None)
    latest, settled = snapshots
    return RecoveryInspection(
        latest=latest,
        settled=settled,
        unresolved=tuple(await store.list_unresolved_tool_effects(run_id=run_id)),
        completed_tools=tuple(
            dict.fromkeys(e.tool_name for e in events if e.kind == 'tool_call_completed' and e.tool_name)
        ),
        failed_tools=tuple(dict.fromkeys(e.tool_name for e in events if e.kind == 'tool_call_failed' and e.tool_name)),
    )

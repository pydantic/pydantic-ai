"""Shared async-context state for `StepPersistence` cross-capability coordination."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass

from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness.step_persistence._types import ContinuableSnapshot

current_run_id: ContextVar[str | None] = ContextVar(
    'pydantic_ai_harness.step_persistence.current_run_id',
    default=None,
)
"""Async-context-local pointer to the active `StepPersistence` `run_id`.

Set by `StepPersistence.wrap_run` for the duration of a run; read by a
nested capability's `for_run` to auto-fill `parent_run_id`, and by
`annotate_tool_effect` to find the in-flight tool's run scope.

A context variable rather than `CapabilityState`, which a run keeps to itself:
its readers are another run (the delegate's `for_run`) and
`annotate_tool_effect`, which gets only a store and a `RunContext`, not the
capability.

Module-level rather than a class attribute so the helpers in `_helpers.py`
and the capability in `_capability.py` can share it without a circular
import.
"""


@dataclass(frozen=True)
class IncrementalSaveHint:
    """Prefix-reuse hint passed from `StepPersistence` to `SqliteStepStore.save_snapshot`.

    Scoped to a single `save_snapshot` call via `incremental_save_hint`. `SqliteStepStore`
    applies the hint only when `store`, `snapshot`, and every item in `snapshot.messages`
    match by identity, so wrapper subclasses keep the fast path while subclasses that
    replace or mutate the snapshot's message list fall back to a full save.
    """

    store: object
    snapshot: ContinuableSnapshot
    messages: tuple[ModelMessage, ...]
    unchanged_prefix: int
    parent_idempotency_key: str | None


incremental_save_hint: ContextVar[IncrementalSaveHint | None] = ContextVar(
    'pydantic_ai_harness.step_persistence.incremental_save_hint',
    default=None,
)
"""Set around one `save_snapshot` call for the store to read.

A per-call value, not run state: `StepStore.save_snapshot` gets no `RunContext`, so a context variable carries it.
"""

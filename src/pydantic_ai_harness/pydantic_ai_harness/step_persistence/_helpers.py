"""Helpers for continuation, forking, provider-validity checks, and tool-effect annotation."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.step_persistence._context import current_run_id
from pydantic_ai_harness.step_persistence._store import StepStore
from pydantic_ai_harness.step_persistence._types import ToolEffectRecord


def is_provider_valid(messages: list[ModelMessage]) -> bool:
    """Return True when `messages` carries no unsettled tool call/result pairing.

    A history passes when:

    1. Every `ToolCallPart` has a matching `ToolReturnPart` later in the
       conversation, and
    2. Every tool return resolves a currently-open tool call (no orphans,
       duplicates, or out-of-order returns), and
    3. No response reuses a `tool_call_id` that is still open, or twice
       within itself: a later return can only answer the newest call, so the
       earlier one is left dangling.

    A retry that answers a call is that call's `ToolReturnPart` carrying
    `outcome='retried'`, so it settles the pairing like any other return. A
    `RetryFeedbackPart` answers no call at all -- providers render it as
    conversation, not as a tool result -- so it needs no open call. A
    tool-bound legacy `RetryPromptPart` in a caller-passed history pairs the
    same way a retried return does.

    Since pydantic-ai 2.10 repairs broken pairing before every model request,
    a failing history is still sendable via `Agent.run(message_history=...)`;
    this predicate classifies snapshots (`complete` vs `interrupted`,
    see `SnapshotState`) rather than gating what gets persisted.
    """
    open_calls: set[str] = set()
    for message in messages:
        if isinstance(message, ModelResponse):
            if not _open_response_calls(message, open_calls):
                return False
            continue
        for tool_call_id in _answered_call_ids(message):
            if tool_call_id not in open_calls:
                return False
            open_calls.discard(tool_call_id)
    return not open_calls


def _open_response_calls(response: ModelResponse, open_calls: set[str]) -> bool:
    """Open `response`'s tool calls in `open_calls`, or report that two of them can't be told apart.

    Repeating an ID within one response makes the two calls indistinguishable, and reusing one that is
    still open leaves the earlier call unanswerable: the later result answers this call instead. Either
    way the pairing a provider reconstructs is not the one the history records.
    """
    call_ids = [part.tool_call_id for part in response.parts if isinstance(part, ToolCallPart)]
    if len(call_ids) != len(set(call_ids)) or not open_calls.isdisjoint(call_ids):
        return False
    open_calls.update(call_ids)
    return True


def _answered_call_ids(request: ModelRequest) -> Iterator[str]:
    """The ids of the tool calls `request` answers, in order: its tool returns and its tool-bound legacy retries."""
    for part in request.parts:
        if isinstance(part, ToolReturnPart):
            yield part.tool_call_id
        # TODO(v3): remove `RetryPromptPart`
        elif isinstance(part, RetryPromptPart) and part.tool_name is not None:  # pyright: ignore[reportDeprecated]
            yield part.tool_call_id


async def continue_run(store: StepStore, *, run_id: str, include_interrupted: bool = False) -> list[ModelMessage]:
    """Load the latest continuable snapshot for `run_id` as a message history.

    Pass the return value to `Agent.run(message_history=...)` to continue
    a delegate's prior investigation instead of starting fresh.

    By default only `complete` snapshots are considered -- points whose tool
    work was settled when captured. `include_interrupted=True` also considers
    `interrupted` rescue points (e.g. a crash mid-tool-cycle): pending tool
    calls may be re-executed or closed out with synthesized returns, so check
    `list_unresolved_tool_effects` first (see `SnapshotState`). To continue
    one with a new prompt when none of its pending calls returned, pass the
    history through `pydantic_ai.messages.repair_messages` first; otherwise
    the run refuses to abandon them.

    Raises `LookupError` if no matching snapshot exists for `run_id` -- e.g.
    the run failed before producing a model response, or it crashed
    mid-tool-cycle and only an `interrupted` rescue point exists.

    Raises `ValueError` if the snapshot holds a stored message that doesn't match the SHA-256 key
    it is stored under.
    """
    snapshot = await store.latest_snapshot(run_id=run_id, include_interrupted=include_interrupted)
    if snapshot is None:
        raise LookupError(f'no continuable snapshot for run_id {run_id!r}')
    return list(snapshot.messages)


async def fork_run(store: StepStore, *, run_id: str, include_interrupted: bool = False) -> list[ModelMessage]:
    """Return a copy of the latest snapshot's messages, intended for a new logical run.

    Semantically identical to `continue_run` at the data layer; the
    distinction is in how the caller treats the returned history (new
    `run_id`, new lineage entry, branching off prior context).

    Raises the same errors as `continue_run`: `LookupError` for no snapshot, and `ValueError` for a
    stored message that doesn't match its SHA-256 key.
    """
    return await continue_run(store, run_id=run_id, include_interrupted=include_interrupted)


async def annotate_tool_effect(
    store: StepStore,
    ctx: RunContext[Any],
    *,
    idempotency_key: str | None = None,
    effect_summary: str | None = None,
) -> None:
    """Attach `idempotency_key` and / or `effect_summary` to the in-flight tool's effect record.

    Call from inside a tool body when the tool writes external state
    (artifacts, labels, PRs, network mutations) so an orchestrator
    inspecting `list_unresolved_tool_effects` after a crash can tell
    whether replay is safe.

    Resolves the active run from the `StepPersistence` `ContextVar` and
    the tool identity from `ctx.tool_call_id` / `ctx.tool_name`. No-op
    when called outside a step-persistence-wrapped tool call. The
    capability's `after_tool_execute` preserves these fields when it
    writes the terminal `completed` / `failed` record.
    """
    run_id = current_run_id.get()
    tool_call_id = ctx.tool_call_id
    tool_name = ctx.tool_name
    if run_id is None or tool_call_id is None or tool_name is None:
        return
    prior = await store.get_tool_effect(run_id=run_id, tool_call_id=tool_call_id)
    if prior is None:
        return
    await store.record_tool_effect(
        ToolEffectRecord(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            run_id=run_id,
            status=prior.status,
            started_at=prior.started_at,
            ended_at=prior.ended_at,
            idempotency_key=idempotency_key if idempotency_key is not None else prior.idempotency_key,
            effect_summary=effect_summary if effect_summary is not None else prior.effect_summary,
        )
    )


def ensure_private_file(path: Path) -> None:
    """Create `path` and its parent directories with owner-only `0o600` permissions when it does not yet exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        os.close(descriptor)

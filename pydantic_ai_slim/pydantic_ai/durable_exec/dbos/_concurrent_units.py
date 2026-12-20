"""Concurrent work in a DBOS workflow, each piece in a workflow of its own (https://github.com/pydantic/pydantic-ai/issues/14500).

DBOS numbers steps in the order they start, and matches a child workflow to the step position it started at. So work
that runs alongside other work gets a step position reserved when it's dispatched, in dispatch order, and runs in a
workflow started from that step, outside the run's workflow, under an ID derived from the run's workflow ID and a key
naming the work. Its steps are numbered in its own workflow, and the reserved step records its result in the run's, so
recovery and a fork replay it from there. A step left unrecorded attaches to the work's workflow by its ID. That
workflow runs the work in this process, with the run's context variables; one DBOS recovers by itself waits for the
run, recovered alongside it, to hand the work over again.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Generator
from contextlib import contextmanager
from contextvars import Context, ContextVar, copy_context
from typing import Any, TypeVar

import anyio
from dbos import DBOS, DBOSContextSetAuth, SetWorkflowID, StepReservation, WorkflowHandleAsync

T = TypeVar('T')

_unit_bodies: dict[str, asyncio.Future[Callable[[], Awaitable[Any]]]] = {}
"""The body of each concurrent unit's workflow, by workflow ID, handed over in this process by the run starting it."""

_running_units: set[str] = set()
"""The concurrent units' workflows executing in this process."""

_HAND_OVER_POLL_SECONDS = 1.0
"""How often a unit DBOS recovered before its run checks whether the run's workflow has ended."""

CONCURRENT_UNITS_PATCH = 'pydantic_ai:concurrent_units'
"""Gates concurrent units, so a workflow recorded without them replays as it ran."""

_units_patched: dict[str, asyncio.Future[bool]] = {}
"""Whether each workflow running here, by ID, runs concurrent work in units, probed when it first dispatches some."""

_open_runs: Counter[str] = Counter()
"""The agent runs open in each workflow running here, by ID, so its probe is forgotten once the last one ends."""

_run_workflow_id: ContextVar[str | None] = ContextVar('_run_workflow_id', default=None)
"""The workflow ID of the agent run open here, which work its units run keeps, unlike `DBOS.workflow_id`."""


@contextmanager
def workflow_run_scope(workflow_id: str) -> Generator[None]:
    """Keep the workflow's probe while an agent run is open in it, and the workflow as the run's."""
    _open_runs[workflow_id] += 1
    token = _run_workflow_id.set(workflow_id)
    try:
        yield
    finally:
        _run_workflow_id.reset(token)
        _open_runs[workflow_id] -= 1
        if not _open_runs[workflow_id]:
            del _open_runs[workflow_id]
            _units_patched.pop(workflow_id, None)


async def units_patched() -> bool:
    """Whether the workflow running here runs concurrent work in units, probing `CONCURRENT_UNITS_PATCH` once.

    Probed from the run's own code where it first dispatches concurrent work, so recovery probes at the same position.
    A unit's own workflow always does.
    """
    workflow_id = DBOS.workflow_id
    assert workflow_id is not None
    if (probe := _units_patched.get(workflow_id)) is not None:
        # Shielded, so a waiter that's cancelled doesn't cancel the probe other runs share.
        return await asyncio.shield(probe)
    probe = _units_patched[workflow_id] = asyncio.get_running_loop().create_future()
    try:
        # Nothing else in the workflow starts a step during the probe: it runs before concurrent work is dispatched.
        patched = await DBOS.patch_async(CONCURRENT_UNITS_PATCH)
    except BaseException as error:
        # The probe didn't happen, so the next caller probes again.
        del _units_patched[workflow_id]
        probe.set_exception(error)
        probe.exception()  # Retrieved here, so an unawaited probe doesn't warn.
        raise
    probe.set_result(patched)
    return patched


def run_workflow_id() -> str | None:
    """The workflow ID of the agent run open here, also in its units' workflows, or the workflow's outside a run."""
    return _run_workflow_id.get() or DBOS.workflow_id


def _unit_body(unit_id: str) -> asyncio.Future[Callable[[], Awaitable[Any]]]:
    return _unit_bodies.setdefault(unit_id, asyncio.get_running_loop().create_future())


async def run_handed_over_unit(run_workflow_id: str) -> Any:
    """Run the body the run handed over for this unit's workflow, waiting for it if DBOS recovered the unit first.

    A unit whose run's workflow has ended won't be handed over again, so it fails instead of waiting forever.
    """
    unit_id = DBOS.workflow_id
    assert unit_id is not None
    _running_units.add(unit_id)
    try:
        handed_over = _unit_body(unit_id)
        while not handed_over.done():
            # Outside this workflow's context, so the check isn't recorded as one of its steps.
            status = await asyncio.create_task(DBOS.get_workflow_status_async(run_workflow_id), context=Context())
            if status is None or status.status not in ('PENDING', 'ENQUEUED'):
                _unit_bodies.pop(unit_id, None)
                raise RuntimeError(f'The workflow {run_workflow_id!r} that started this unit has ended.')
            await asyncio.wait({handed_over}, timeout=_HAND_OVER_POLL_SECONDS)
        return await handed_over.result()()
    finally:
        _running_units.discard(unit_id)


async def _run_unit_workflow(
    workflow: Callable[[str], Coroutine[Any, Any, Any]],
    unit_id: str,
    run_workflow_id: str,
    auth: tuple[str | None, list[str] | None],
) -> Any:
    """Run a unit's workflow in this process, or attach to it, and return its result, outside any workflow.

    The unit's work is handed over in this process, so its workflow runs here: called directly, DBOS runs a new or
    pending workflow in the calling process (or returns a finished one's recorded result) rather than queueing it
    for any worker, as `DBOS.resume_workflow` would. One DBOS already recovered here is attached to.
    """
    if unit_id in _running_units:
        handle: WorkflowHandleAsync[Any] = await DBOS.retrieve_workflow_async(unit_id)
        return await handle.get_result(polling_interval_sec=0.1)
    with DBOSContextSetAuth(*auth), SetWorkflowID(unit_id):
        return await workflow(run_workflow_id)


def unit_workflow_id(key: str) -> str:
    """The ID of the unit `key` names in the workflow running here: a fixed-length digest, so no key can alias another."""
    return f'{DBOS.workflow_id}-unit-{hashlib.sha256(key.encode()).hexdigest()[:32]}'


async def run_unit(
    workflow: Callable[[str], Coroutine[Any, Any, Any]],
    unit_id: str,
    reservation: StepReservation,
    name: str,
    body: Callable[[], Awaitable[T]],
) -> T:
    """Run `body` in the unit workflow `unit_id`, recording its result at `reservation` as the step `name`."""
    run_workflow_id = DBOS.workflow_id
    assert run_workflow_id is not None
    run_context = copy_context()
    unit_tasks: list[asyncio.Task[Any]] = []

    async def in_unit() -> T:
        unit_tasks.extend(filter(None, [asyncio.current_task()]))
        unit_context = copy_context()
        for var, value in run_context.items():
            # DBOS's own context variables, set in the unit's context, name the unit's workflow.
            if var not in unit_context:
                var.set(value)
        return await body()

    handed_over = _unit_body(unit_id)
    # Handed over once per unit until a call can be dispatched before it runs (#16537).
    if not handed_over.done():  # pragma: no branch
        handed_over.set_result(in_unit)

    # Started outside the run's workflow, under the run's identity, so its steps check the same roles.
    auth = (DBOS.authenticated_user, DBOS.authenticated_roles)

    async def start_and_wait() -> T:
        return await asyncio.create_task(
            _run_unit_workflow(workflow, unit_id, run_workflow_id, auth), context=Context()
        )

    try:
        return await reservation.run_async({'name': name}, start_and_wait)
    except anyio.get_cancelled_exc_class():
        # Stop the unit as a crash would, leaving its workflow for recovery, rather than cancel it in DBOS.
        for task in unit_tasks:
            task.cancel()
        raise
    finally:
        _unit_bodies.pop(unit_id, None)

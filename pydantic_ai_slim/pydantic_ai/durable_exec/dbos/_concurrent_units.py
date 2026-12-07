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
from collections.abc import Awaitable, Callable, Coroutine
from contextvars import Context, copy_context
from typing import Any, TypeVar

import anyio
from dbos import DBOS, SetWorkflowID, StepReservation, WorkflowHandleAsync, error as dbos_error

T = TypeVar('T')

_unit_bodies: dict[str, asyncio.Future[Callable[[], Awaitable[Any]]]] = {}
"""The body of each concurrent unit's workflow, by workflow ID, handed over in this process by the run starting it."""

_running_units: set[str] = set()
"""The concurrent units' workflows executing in this process."""

CONCURRENT_UNITS_PATCH = 'pydantic_ai:concurrent_units'
"""Gates concurrent units, so a workflow recorded without them replays as it ran."""

_units_patched: dict[str, asyncio.Future[bool]] = {}
"""Whether each workflow running here, by ID, runs concurrent work in units, probed by its first agent run."""


async def probe_units_patch() -> str | None:
    """Probe `CONCURRENT_UNITS_PATCH` once per workflow, returning the workflow ID if this run probed it."""
    workflow_id = DBOS.workflow_id
    assert workflow_id is not None
    if workflow_id in _running_units:
        return None
    if (probe := _units_patched.get(workflow_id)) is not None:
        await probe
        return None
    probe = _units_patched[workflow_id] = asyncio.get_running_loop().create_future()
    try:
        patched = await DBOS.patch_async(CONCURRENT_UNITS_PATCH)
    except dbos_error.DBOSPatchNondeterminismError:
        # Other work in the workflow started a step during the probe, which recorded nothing; recovery's probe finds
        # that step at this position, so it takes the same branch.
        patched = False
    probe.set_result(patched)
    return workflow_id


def units_enabled() -> bool:
    """Whether the workflow running here runs concurrent work in units: a unit's own workflow always does."""
    workflow_id = DBOS.workflow_id
    if workflow_id in _running_units:
        return True
    probe = _units_patched.get(workflow_id or '')
    return probe is not None and probe.done() and probe.result()


def _unit_body(unit_id: str) -> asyncio.Future[Callable[[], Awaitable[Any]]]:
    return _unit_bodies.setdefault(unit_id, asyncio.get_running_loop().create_future())


async def run_handed_over_unit() -> Any:
    """Run the body the run handed over for this unit's workflow, waiting for it if DBOS recovered the unit first."""
    unit_id = DBOS.workflow_id
    assert unit_id is not None
    _running_units.add(unit_id)
    try:
        body = await _unit_body(unit_id)
        return await body()
    finally:
        _running_units.discard(unit_id)


async def _run_unit_workflow(workflow: Callable[[], Coroutine[Any, Any, Any]], unit_id: str) -> Any:
    """Start a unit's workflow, or attach to it, and wait for its result, outside any workflow."""
    status = await DBOS.get_workflow_status_async(unit_id)
    if status is None:
        with SetWorkflowID(unit_id):
            handle = await DBOS.start_workflow_async(workflow)
        return await handle.get_result()
    if status.status == 'PENDING' and unit_id not in _running_units:
        # Left pending by a crash or a cancellation, and not being recovered here: run it again.
        await DBOS.resume_workflow_async(unit_id)
    handle: WorkflowHandleAsync[Any] = await DBOS.retrieve_workflow_async(unit_id)
    return await handle.get_result(polling_interval_sec=0.1)


def end_units_probe(workflow_id: str) -> None:
    """Forget the probe of the workflow whose run probed it, as that run ends."""
    _units_patched.pop(workflow_id, None)


async def run_unit(
    workflow: Callable[[], Coroutine[Any, Any, Any]],
    unit_id: str,
    body: Callable[[], Awaitable[T]],
    reservation: StepReservation,
    name: str,
) -> T:
    """Run `body` in the unit workflow `unit_id`, recording its result at `reservation` as the step `name`."""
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
    if not handed_over.done():
        handed_over.set_result(in_unit)

    async def start_and_wait() -> T:
        return await asyncio.create_task(_run_unit_workflow(workflow, unit_id), context=Context())

    try:
        return await reservation.run_async({'name': name}, start_and_wait)
    except anyio.get_cancelled_exc_class():
        # Stop the unit as a crash would, leaving its workflow for recovery, rather than cancel it in DBOS.
        for task in unit_tasks:
            task.cancel()
        raise
    finally:
        _unit_bodies.pop(unit_id, None)

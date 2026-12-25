"""What a `shell` call needs to know about the Temporal activity it runs in.

A tool's Temporal activity calls the workspace directly, and nothing in the activity body is replayed, so the call can
read the clock there. Temporal also gives up on an attempt that runs past its timeout, or that a worker shutting down
abandons, and runs the activity again with the same run context, so the job the attempt started is the one the next
attempt attaches to (see `_toolset._job_id`).

Both apply only to a tool call Pydantic AI runs as an activity, whose run context it rebuilt there: a plain run inside
an activity of the user's own starts a new run on each attempt, which never finds the earlier job. Everywhere else,
which includes every other engine, these return `None` and `False`, and the call keeps its engine-neutral behavior.

`temporalio` is imported only when it is loaded already, so the optional extra is never imported here.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunContext
from pydantic_ai.durable_exec import DurableRunContext

if TYPE_CHECKING:
    from temporalio.activity import Info


def _activity_info(ctx: RunContext[Any]) -> Info | None:
    """The activity's info when `ctx` is a tool call's context rebuilt in a Temporal activity, else `None`."""
    if 'temporalio.activity' not in sys.modules:
        return None  # pragma: lax no cover - whether a test imported it first depends on test order
    from temporalio import activity

    return activity.info() if activity.in_activity() and isinstance(ctx, DurableRunContext) else None


def _attempt_ends(info: Info) -> list[datetime]:
    """When Temporal times out this attempt: at its start-to-close and the activity's schedule-to-close timeouts.

    Heartbeat timeouts are left out: every Pydantic AI activity heartbeats in the background.
    """
    return [
        start + timeout
        for start, timeout in (
            (info.started_time, info.start_to_close_timeout),
            (info.scheduled_time, info.schedule_to_close_timeout),
        )
        if timeout
    ]


def _start_to_close_passed(info: Info) -> bool:
    """Whether the attempt's start-to-close timeout has passed, so the server may have timed it out."""
    timeout = info.start_to_close_timeout
    return bool(timeout) and info.started_time + timeout <= datetime.now(UTC)


def unit_time_left(ctx: RunContext[Any]) -> float | None:
    """Seconds until Temporal times out the activity attempt running this tool call, or `None` outside one."""
    if (info := _activity_info(ctx)) is None or not (ends := _attempt_ends(info)):
        return None
    return (min(ends) - datetime.now(UTC)).total_seconds()


def unit_abandoned(ctx: RunContext[Any]) -> bool:
    """Whether Temporal cancelled the activity attempt running this tool call to run it again, rather than to stop it.

    That is a timed-out attempt or a worker shutting down, with an attempt left under the retry policy and time left
    before the schedule-to-close timeout. A cancellation the workflow requested, as cancelling the run does, is not.

    Temporal reports `not_found` alone both when the server timed the attempt out before the worker did and when the
    workflow has closed, so it counts as a timeout only once the attempt's start-to-close timeout has passed. A
    workflow that closes after that is taken for a timeout too, and its command is left running.
    """
    if (info := _activity_info(ctx)) is None:
        return False
    from temporalio import activity

    details = activity.cancellation_details()
    if details is None or details.cancel_requested:
        return False
    if not (details.timed_out or details.worker_shutdown or (details.not_found and _start_to_close_passed(info))):
        return False
    policy = info.retry_policy
    if policy is not None and 0 < policy.maximum_attempts <= info.attempt:
        return False
    timeout = info.schedule_to_close_timeout
    return not timeout or info.scheduled_time + timeout > datetime.now(UTC)

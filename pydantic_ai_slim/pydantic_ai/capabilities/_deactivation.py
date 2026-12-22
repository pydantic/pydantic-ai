"""When capabilities are deactivated, and what to raise once every one was and some `on_deactivate` raised."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .abstract import durable_container_spec

if TYPE_CHECKING:
    from .._run_context import RunContext


def suspends_run(ctx: RunContext[Any], error: BaseException) -> bool:
    """Whether `error` is the one the run's durable engine suspends it with, to resume it in a later invocation.

    An engine like AWS Lambda, Absurd or pgtask suspends a run by ending it with an error in its
    `control_flow_error_types`. The run isn't over then, so what it activated stays active: deactivating it would record
    the durable operations of `on_deactivate` past the point the run resumes from, where the resumed run meets them in
    place of its next step. The resumed run deactivates it at its own end.
    """
    spec = durable_container_spec(list(ctx.capabilities.values()))
    return spec is not None and isinstance(error, spec.control_flow_error_types)


def raise_deactivation_errors(errors: Sequence[Exception]) -> None:
    """Raise what `on_deactivate` raised once all were called: one error as is, several as an `ExceptionGroup`."""
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise ExceptionGroup('`on_deactivate` failed', list(errors))

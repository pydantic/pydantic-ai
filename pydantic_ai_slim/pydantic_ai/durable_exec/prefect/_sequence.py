from __future__ import annotations

from prefect.context import FlowRunContext


def next_flow_sequence(context: FlowRunContext, key: str) -> int:
    """Return the next zero-based count of `key` in this flow attempt; retries rebuild the counters."""
    sequence = context.task_run_dynamic_keys.get(key, 0)
    assert isinstance(sequence, int)
    context.task_run_dynamic_keys[key] = sequence + 1
    return sequence

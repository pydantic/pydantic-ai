"""pgtask durability capability: checkpoint an agent's I/O into pgtask steps for crash-resume."""

from pydantic_ai_harness._replay_divergence import ReplayDivergenceError
from pydantic_ai_harness.pgtask._capability import PGTaskDurability, PGTaskParallelExecutionMode
from pydantic_ai_harness.pgtask._external_events import fail_external_event, resolve_external_event
from pydantic_ai_harness.pgtask._operation_backend import CheckpointDecodeError

__all__ = [
    'CheckpointDecodeError',
    'PGTaskDurability',
    'PGTaskParallelExecutionMode',
    'ReplayDivergenceError',
    'fail_external_event',
    'resolve_external_event',
]

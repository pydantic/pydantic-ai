from __future__ import annotations

try:
    import dbos  # noqa: F401  # pyright: ignore[reportUnusedImport]
except ImportError as _import_error:
    raise ImportError(
        'Please install the `dbos` package to use the DBOS integration, '
        'you can use the `dbos` optional group — `pip install "pydantic-ai-slim[dbos]"`'
    ) from _import_error

from ._agent import DBOSAgent, DBOSParallelExecutionMode  # pyright: ignore[reportDeprecated]
from ._durability import DBOSDurability
from ._external_events import fail_external_event, resolve_external_event
from ._inbox import SendToRunStatus, send_to_run
from ._model import DBOSModel
from ._operation_names import DBOSOperationNamer
from ._utils import ChildWorkflowConfig, StepConfig

__all__ = [
    'ChildWorkflowConfig',
    'DBOSAgent',
    'DBOSDurability',
    'DBOSModel',
    'DBOSOperationNamer',
    'DBOSParallelExecutionMode',
    'SendToRunStatus',
    'StepConfig',
    'fail_external_event',
    'resolve_external_event',
    'send_to_run',
]

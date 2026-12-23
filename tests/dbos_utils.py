"""Fast DBOS test launch helper: lowers SQLite notification, queue, and result polling intervals from 1s to 10ms."""

from __future__ import annotations

from dbos import DBOS, DBOSConfig
from dbos._core import (
    WorkflowHandleAsyncPolling,
    WorkflowHandleAsyncTask,
    WorkflowHandleFuture,
    WorkflowHandlePolling,
)

_FAST_POLL_INTERVAL_SEC = 0.01
_HANDLE_CLASSES = (
    WorkflowHandleAsyncPolling,
    WorkflowHandleAsyncTask,
    WorkflowHandleFuture,
    WorkflowHandlePolling,
)


def launch_dbos(config: DBOSConfig) -> DBOS:
    """Create and launch a local SQLite DBOS instance with 10ms polling intervals.

    DBOS defaults `notification_listener_polling_interval_sec`, its internal queue's
    `_polling_interval_sec`, and `WorkflowHandle*.get_result(polling_interval_sec=...)`
    to 1.0s, adding ~1s to every `DBOS.destroy()` and ~1-2s to every `fork_workflow_async`
    + `get_result()`. Lowering all three to 10ms preserves workflow, step, and recovery
    semantics while eliminating multi-minute sleeps across the DBOS suites.
    """
    for handle_cls in _HANDLE_CLASSES:
        get_result: object = getattr(handle_cls, 'get_result')
        kwdefaults: dict[str, object] | None = getattr(get_result, '__kwdefaults__', None)
        if kwdefaults is not None and 'polling_interval_sec' in kwdefaults:  # pragma: no branch
            kwdefaults['polling_interval_sec'] = _FAST_POLL_INTERVAL_SEC
    fast_config: DBOSConfig = {'notification_listener_polling_interval_sec': _FAST_POLL_INTERVAL_SEC, **config}
    instance = DBOS(config=fast_config)
    instance._registry.get_internal_queue()._polling_interval_sec = (  # pyright: ignore[reportPrivateUsage]
        _FAST_POLL_INTERVAL_SEC
    )
    DBOS.launch()
    return instance

"""Fast DBOS test launch helper: lowers SQLite notification, queue, and result polling intervals from 1s to 10ms."""

from __future__ import annotations

from typing import Any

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
_ORIGINAL_POLL_DEFAULTS: dict[type[object], object] = {}


def _restore_polling_defaults() -> None:
    for handle_cls, original in _ORIGINAL_POLL_DEFAULTS.items():
        kwdefaults: dict[str, object] | None = getattr(getattr(handle_cls, 'get_result'), '__kwdefaults__', None)
        if kwdefaults is not None and 'polling_interval_sec' in kwdefaults:  # pragma: no branch
            kwdefaults['polling_interval_sec'] = original


_original_dbos_destroy = DBOS.__dict__['destroy'].__func__


@classmethod
def _destroy_and_restore(cls: type[DBOS], *args: Any, **kwargs: Any) -> None:
    try:
        _original_dbos_destroy(cls, *args, **kwargs)
    finally:
        _restore_polling_defaults()


setattr(DBOS, 'destroy', _destroy_and_restore)


def launch_dbos(config: DBOSConfig) -> DBOS:
    """Create and launch a local SQLite DBOS instance with 10ms polling intervals.

    DBOS defaults `notification_listener_polling_interval_sec`, its internal queue's
    `_polling_interval_sec`, and `WorkflowHandle*.get_result(polling_interval_sec=...)`
    to 1.0s, adding ~1s to every `DBOS.destroy()` and ~1-2s to every `fork_workflow_async`
    + `get_result()`. Lowering all three to 10ms preserves workflow, step, and recovery
    semantics while eliminating multi-minute sleeps across the DBOS suites; `DBOS.destroy()`
    restores the original `WorkflowHandle*` defaults on teardown.
    """
    for handle_cls in _HANDLE_CLASSES:
        get_result: object = getattr(handle_cls, 'get_result')
        kwdefaults: dict[str, object] | None = getattr(get_result, '__kwdefaults__', None)
        if kwdefaults is not None and 'polling_interval_sec' in kwdefaults:  # pragma: no branch
            _ORIGINAL_POLL_DEFAULTS.setdefault(handle_cls, kwdefaults['polling_interval_sec'])
            kwdefaults['polling_interval_sec'] = _FAST_POLL_INTERVAL_SEC
    fast_config: DBOSConfig = {'notification_listener_polling_interval_sec': _FAST_POLL_INTERVAL_SEC, **config}
    instance = DBOS(config=fast_config)
    instance._registry.get_internal_queue()._polling_interval_sec = (  # pyright: ignore[reportPrivateUsage]
        _FAST_POLL_INTERVAL_SEC
    )
    DBOS.launch()
    return instance

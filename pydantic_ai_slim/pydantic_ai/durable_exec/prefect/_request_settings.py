"""Settings capabilities add with `resolve_model_settings`, resolved in the flow just before a model request's task.

Prefect computes a task's cache key before the task runs, so settings the task resolved itself couldn't fork the key:
two nested runs in one flow with the same inputs, whose enclosing runs' capabilities add different credentials, would
share a key, and one would be given the other's response. So they're resolved in the flow, and handed to the task, which
Prefect runs in the flow's process, through a `ContextVar`: never as a task parameter, which Prefect records in its API.
Settings with a credential-shaped header aren't keyed at all: the task runs uncached, as a digest Prefect persists could
be guessed back to a low-entropy credential.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeGuard

from prefect.cache_policies import NO_CACHE

from pydantic_ai._request_settings import credential_header_names
from pydantic_ai.settings import ModelSettings

if TYPE_CHECKING:
    from ._types import TaskConfig

__all__ = (
    'DispatchedRequestSettings',
    'dispatch_request_settings',
    'dispatched_request_settings',
    'uncached_if_settings_unkeyable',
)

_DIGEST_DOMAIN = 'pydantic_ai:request-settings:'


@dataclass(frozen=True)
class DispatchedRequestSettings:
    """The settings resolved for the model request whose task is being dispatched."""

    settings: ModelSettings | None
    """What the capabilities added, merged over the task's recorded settings inside the task."""

    digest: str | None
    """A digest of `settings` the default cache policy adds to the task's key, or `None` when they're empty."""

    cacheable: bool
    """Whether the task may be cached: `False` when `settings` hold a credential-shaped header or a value that isn't plain
    JSON."""


_DISPATCHED: ContextVar[DispatchedRequestSettings | None] = ContextVar(
    'pydantic_ai_prefect_dispatched_request_settings', default=None
)

_warned_uncacheable = False


def _is_dict(value: Any) -> TypeGuard[dict[Any, Any]]:
    return isinstance(value, dict)


def _is_list(value: Any) -> TypeGuard[list[Any]]:
    return isinstance(value, list)


def _is_plain_json(value: Any) -> bool:
    """Whether `value` has exactly one JSON form, so equal digests mean equal settings.

    Anything else, like an HTTP client, a callable, bytes or a tuple, would need a fallback such as its `repr`, which
    can be the same for two tenants' settings and would let them share a cache entry.
    """
    if value is None or isinstance(value, str | bool | int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if _is_dict(value):
        return all(isinstance(key, str) and _is_plain_json(item) for key, item in value.items())
    if _is_list(value):
        return all(_is_plain_json(item) for item in value)
    return False


def _digest(settings: ModelSettings) -> str | None:
    if not _is_plain_json(settings):
        return None
    canonical = json.dumps(settings, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(f'{_DIGEST_DOMAIN}{canonical}'.encode()).hexdigest()


def _warn_uncacheable() -> None:
    global _warned_uncacheable
    if _warned_uncacheable:
        return
    _warned_uncacheable = True
    warnings.warn(
        'Settings a capability returned from `resolve_model_settings` hold a value that is not plain JSON, so they '
        "can't be part of the Prefect task's cache key: the model request task runs without a cache, every time. "
        'Return only strings, numbers, booleans, `None`, lists and dicts to keep it cached.',
        UserWarning,
        stacklevel=2,
    )


@contextmanager
def dispatch_request_settings(settings: ModelSettings | None) -> Generator[DispatchedRequestSettings]:
    """Hand `settings` to the model request task dispatched inside this block."""
    if not settings:
        dispatched = DispatchedRequestSettings(settings, digest=None, cacheable=True)
    elif credential_header_names(settings):
        dispatched = DispatchedRequestSettings(settings, digest=None, cacheable=False)
    elif (digest := _digest(settings)) is not None:
        dispatched = DispatchedRequestSettings(settings, digest=digest, cacheable=True)
    else:
        _warn_uncacheable()
        dispatched = DispatchedRequestSettings(settings, digest=None, cacheable=False)
    token = _DISPATCHED.set(dispatched)
    try:
        yield dispatched
    finally:
        _DISPATCHED.reset(token)


def dispatched_request_settings() -> DispatchedRequestSettings | None:
    """The settings resolved for the model request task being dispatched or run, if any."""
    return _DISPATCHED.get()


def uncached_if_settings_unkeyable(config: TaskConfig) -> TaskConfig:
    """`config` for the model request task being dispatched, with its cache off if its settings can't be keyed.

    Turned off rather than keyed without them: whatever stood in for them could be the same for two tenants.
    """
    if (dispatched := _DISPATCHED.get()) is None or dispatched.cacheable:
        return config
    uncached = config.copy()
    uncached['cache_policy'] = NO_CACHE
    return uncached

"""Events emitted by `WarnOnCacheBusts`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

from pydantic_ai import CapabilityEvent

WARN_ON_CACHE_BUSTS_EVENTS = 'warn_on_cache_busts'

AlertingCollapseReason: TypeAlias = Literal['unexpected', 'unknown']
"""Collapse classifications that alert (`CacheBustWarning` and `CacheBustDetectedEvent`)."""


@dataclass(kw_only=True)
class CacheBustDetectedEvent(CapabilityEvent, namespace=WARN_ON_CACHE_BUSTS_EVENTS):
    """A model response read back far fewer cached tokens than an earlier request established."""

    step: int
    """1-based model request number within the run."""

    reason: AlertingCollapseReason
    """How the collapse was classified against the provider's cache retention window."""

    established_tokens: int
    """The cached-prefix size the request was judged against."""

    cache_read_tokens: int
    """The cached tokens the request read back."""

    missed_tokens: int
    """Previously established tokens that were not read back."""

    earlier_run: bool
    """Whether the established prefix came from an earlier run of this conversation rather than this run."""

    idle_seconds: float
    """Seconds elapsed since the previous request for the same cache key."""

    retention_seconds: float | None = None
    """The provider's resolved cache retention window in seconds, when known."""

    provider_name: str | None = None
    """Provider that served the collapsing response, when reported."""

    model_name: str | None = None
    """Model that served the collapsing response, when reported."""


@dataclass(kw_only=True)
class CacheNotEnabledEvent(CapabilityEvent, namespace=WARN_ON_CACHE_BUSTS_EVENTS):
    """A request long enough to cache went to a model whose prompt caching was not configured."""

    step: int
    """1-based model request number within the run."""

    input_tokens: int
    """Input tokens sent uncached on the request."""

    provider_name: str | None = None
    """Provider that served the request, when reported."""

    model_name: str | None = None
    """Model that served the request, when reported."""

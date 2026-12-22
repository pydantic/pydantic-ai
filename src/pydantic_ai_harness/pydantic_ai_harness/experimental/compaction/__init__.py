"""Deprecated import location for `pydantic_ai_harness.compaction`.

This capability graduated out of `experimental`; importing from here still works but
emits a `HarnessDeprecationWarning`. Import from `pydantic_ai_harness.compaction` instead.
"""

from pydantic_ai_harness.compaction import (
    ClampOversizedMessages,
    ClearToolResults,
    DeduplicateFileReads,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
    TranscriptHandleProvider,
    WarningKind,
    WarnNearLimits,
    estimate_token_count,
    is_pinned,
    pin,
    reinject_pinned,
)
from pydantic_ai_harness.compaction._removed import REMOVED_NAMES, removed_name_error
from pydantic_ai_harness.experimental._warn import warn_moved

warn_moved('compaction', 'compaction')

LimitWarner = WarnNearLimits
SlidingWindow = SlidingWindowCompaction

__all__ = [
    'ClampOversizedMessages',
    'ClearToolResults',
    'DeduplicateFileReads',
    'LimitWarner',
    'SlidingWindow',
    'SummarizingCompaction',
    'TieredCompaction',
    'TranscriptHandleProvider',
    'WarningKind',
    'estimate_token_count',
    'is_pinned',
    'pin',
    'reinject_pinned',
]


def __getattr__(name: str) -> object:
    if name in REMOVED_NAMES:
        raise removed_name_error(name, __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

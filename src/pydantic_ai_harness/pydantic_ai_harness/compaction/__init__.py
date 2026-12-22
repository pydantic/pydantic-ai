"""Compaction capabilities: keep an agent's conversation history within the context window.

Each capability lives in its own module; shared utilities (token estimation, tool-pair-safe
cutoffs, in-place clearing) live in `_shared`, and what the `compact_history` handlers share in `_handler`.
"""

from pydantic_ai_harness._warn import warn_class_renamed
from pydantic_ai_harness.compaction._clamp_oversized_messages import ClampOversizedMessages
from pydantic_ai_harness.compaction._clear_tool_results import ClearToolResults
from pydantic_ai_harness.compaction._compact_on_request import CompactOnRequest
from pydantic_ai_harness.compaction._context_window import (
    DEFAULT_CONTEXT_WINDOW,
    resolve_context_window,
)
from pydantic_ai_harness.compaction._deduplicate_file_reads import DeduplicateFileReads
from pydantic_ai_harness.compaction._events import REPORT_CONTEXT_USAGE_EVENTS, ContextUsageMeasuredEvent
from pydantic_ai_harness.compaction._fallback_compaction import FallbackCompaction
from pydantic_ai_harness.compaction._in_context_compaction import InContextCompaction
from pydantic_ai_harness.compaction._manual import compact_now
from pydantic_ai_harness.compaction._pinning import PinnedPart, PinSource, is_pinned, pin, reinject_pinned
from pydantic_ai_harness.compaction._prune_tool_results import PruneToolResults
from pydantic_ai_harness.compaction._receipts import CompactionReceiptPart, TranscriptHandleProvider
from pydantic_ai_harness.compaction._relevance_compaction import RelevanceCompaction
from pydantic_ai_harness.compaction._removed import REMOVED_NAMES, removed_name_error
from pydantic_ai_harness.compaction._report_context_usage import ContextUsage, ReportContextUsage
from pydantic_ai_harness.compaction._reset_compaction import (
    CurrentStatePart,
    ResetCompaction,
    ResetNotice,
    ResetNoticePart,
    default_reset_notice,
)
from pydantic_ai_harness.compaction._shared import (
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_token_count,
)
from pydantic_ai_harness.compaction._sliding_window_compaction import SlidingWindowCompaction
from pydantic_ai_harness.compaction._summarizing_compaction import SummarizingCompaction, drain_summary_events
from pydantic_ai_harness.compaction._tiered_compaction import TieredCompaction
from pydantic_ai_harness.compaction._warn_near_limits import LimitWarningPart, WarningKind, WarnNearLimits

__all__ = [
    'DEFAULT_CONTEXT_WINDOW',
    'ClampOversizedMessages',
    'ClearToolResults',
    'CompactOnRequest',
    'CompactionReceiptPart',
    'ContextUsage',
    'ContextUsageMeasuredEvent',
    'CurrentStatePart',
    'REPORT_CONTEXT_USAGE_EVENTS',
    'RelevanceCompaction',
    'ReportContextUsage',
    'ResetCompaction',
    'ResetNotice',
    'ResetNoticePart',
    'DeduplicateFileReads',
    'FallbackCompaction',
    'InContextCompaction',
    'LimitWarningPart',
    'PinSource',
    'PinnedPart',
    'PruneToolResults',
    'SlidingWindowCompaction',
    'SummarizingCompaction',
    'TieredCompaction',
    'TranscriptHandleProvider',
    'WarnNearLimits',
    'WarningKind',
    'compact_now',
    'default_reset_notice',
    'drain_summary_events',
    'estimate_context_tokens',
    'estimate_message_tokens',
    'estimate_token_count',
    'is_pinned',
    'pin',
    'reinject_pinned',
    'resolve_context_window',
]

_RENAMED = {
    'ContextUsageEvent': ContextUsageMeasuredEvent,
    'LimitWarner': WarnNearLimits,
    'SlidingWindow': SlidingWindowCompaction,
}


def __getattr__(name: str) -> object:
    renamed = _RENAMED.get(name)
    if renamed is not None:
        warn_class_renamed(name, renamed.__name__, 'pydantic_ai_harness.compaction')
        return renamed
    if name in REMOVED_NAMES:
        raise removed_name_error(name, __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

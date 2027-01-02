"""How `SummarizingCompaction` stores its summary, and how it recognizes one it wrote."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Generic, TypeGuard

from typing_extensions import TypeIs

from pydantic_ai._usage_attribution import UnreportedUsage, UsageReport
from pydantic_ai.capabilities.abstract import _held_to_ceiling  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponsePart,
    SystemPromptPart,
)
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness._provenance import harness_origin

SUMMARY_METADATA_KEY = 'pydantic-ai-harness.compaction.summary.v1'
"""`CompactionPart.metadata` key marking a summary `SummarizingCompaction` wrote.

Metadata never reaches the model, so a summary is recognized by this marker rather than by its text
or its part type, and a `CompactionPart` an application wrote itself is never mistaken for one. The
marker is on the part, not the message, so it survives the history cleanup that merges adjacent
requests.
"""

SUMMARY_TIME_METADATA_KEY = 'pydantic-ai-harness.compaction.summary.created_at'
"""`CompactionPart.metadata` key holding when `SummarizingCompaction` wrote the summary, as an ISO 8601 string.

The summary's request takes the timestamp of the request it is merged with, which can be an older prompt the
compaction preserved, so the time it was written is kept on the part.
"""


@dataclass(frozen=True)
class WrittenSummary:
    """A summary and when it was written, recorded together by a durable engine so a replay restores both."""

    text: str
    created_at: datetime
    summary_calls: int = 1
    """The number of requests the summary was written in; a result recorded before it was kept wrote it in one."""
    usage: RequestUsage | None = None
    """The tokens and cost of writing it; a result recorded before it was kept counted them in the run's usage."""
    reported: UsageReport = UsageReport()
    """Where the telemetry of the run that wrote it reported `usage`, so that of the run it's for leaves it out."""

    @property
    def unreported_usage(self) -> UnreportedUsage | None:
        """The usage the telemetry of the run it's for reports, or `None` for all of it."""
        if self.usage is None or self.reported == UsageReport():
            return None
        return UnreportedUsage.of(self.usage, self.reported)


def summary_request(summary: str, created_at: datetime | None = None) -> ModelRequest:
    """The request holding *summary*: a provider-less `CompactionPart`, marked as this capability's own.

    Core's provider models send such a part as framed user-voice text. *created_at* is recorded on the part
    when given; a summary replayed from a result recorded before the time was kept goes without it.
    """
    metadata: dict[str, Any] = {SUMMARY_METADATA_KEY: True}
    if created_at is not None:
        metadata[SUMMARY_TIME_METADATA_KEY] = created_at.isoformat()
    return ModelRequest(
        parts=[CompactionPart(content=summary, metadata=metadata)], timestamp=created_at or datetime.now(UTC)
    )


def summary_time(part: ModelRequestPart | ModelResponsePart) -> datetime | None:
    """When `SummarizingCompaction` wrote *part*, or `None` when it isn't a summary it wrote or the time is unreadable."""
    if not is_summary_part(part):
        return None
    assert part.metadata is not None
    value = part.metadata.get(SUMMARY_TIME_METADATA_KEY)
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def is_summary_part(part: ModelRequestPart | ModelResponsePart) -> TypeIs[CompactionPart]:
    """Whether *part* is a summary written by `SummarizingCompaction`.

    That is the whole record: the marker, no provider data, and a summary to read. Anything else
    carrying the marker is left alone as ordinary content.
    """
    return (
        isinstance(part, CompactionPart)
        and part.metadata is not None
        and part.metadata.get(SUMMARY_METADATA_KEY) is True
        and part.provider_name is None
        and part.id is None
        and part.provider_details is None
        and bool(part.content)
    )


SUMMARY_PREFIX = 'Summary of previous conversation:\n\n'
"""The text opening the summary `SystemPromptPart` that earlier releases wrote; summaries are now a `CompactionPart`."""


def is_legacy_summary(part: ModelRequestPart | ModelResponsePart) -> TypeGuard[SystemPromptPart]:
    """Whether *part* is a summary written by a release that stored it as a system prompt.

    Recognized by its text, since those releases set no metadata on it, so a user system prompt that opens with the
    same sentence counts too. A system prompt a harness capability marked with its `origin`, such as a lasting
    `SystemReminders` reminder, is that capability's and never a summary.
    """
    return (
        isinstance(part, SystemPromptPart)
        and part.content.startswith(SUMMARY_PREFIX)
        and harness_origin(part.metadata) is None
    )


def migrate_legacy_summaries(messages: list[ModelMessage]) -> list[ModelMessage]:
    """*messages* with the summary an earlier release stored as a system prompt rewritten as today's summary.

    A model wrote that summary, but as a `SystemPromptPart` it's sent as the application's own words. It becomes the
    `CompactionPart` `SummarizingCompaction` writes today, which is sent as data from the summarization model, in the
    request it was in, after that request's leading system prompts. Each pass of those releases put its summary ahead
    of the older ones and folded them into it, so the first is the newest, and the older ones are left out. A
    request-scoped prompt, such as a `SystemReminders` reminder, is never a summary, whatever its text. Returns
    *messages* itself when there's none.
    """
    if not any(isinstance(message, ModelRequest) and any(map(_migrates, message.parts)) for message in messages):
        return messages
    migrated: list[ModelMessage] = []
    newest_found = False
    for message in messages:
        if not (isinstance(message, ModelRequest) and any(map(_migrates, message.parts))):
            migrated.append(message)
            continue
        parts = _migrated_parts(message, keep_newest=not newest_found)
        newest_found = True
        if parts:
            migrated.append(replace(message, parts=parts))
    return migrated


def _migrated_parts(message: ModelRequest, *, keep_newest: bool) -> list[ModelRequestPart]:
    """*message*'s parts without its legacy summaries, plus, when *keep_newest*, the first as today's summary."""
    parts = [part for part in message.parts if not _migrates(part)]
    if keep_newest:
        newest = next(part for part in message.parts if _migrates(part))
        [summary] = summary_request(newest.content[len(SUMMARY_PREFIX) :], newest.timestamp).parts
        leading = next(
            (index for index, part in enumerate(parts) if not isinstance(part, SystemPromptPart)), len(parts)
        )
        parts.insert(leading, summary)
    return parts


def _migrates(part: ModelRequestPart) -> TypeGuard[SystemPromptPart]:
    # A dynamic prompt is the application's own, written again by its function: earlier releases' summaries had
    # neither a `dynamic_ref` nor a `context_id`.
    return is_legacy_summary(part) and part.scope != 'request' and part.dynamic_ref is None and part.context_id is None


class MigratesLegacySummaries(Generic[AgentDepsT]):
    """Rewrites the summaries earlier releases stored as system prompts, in the run's history, before each request.

    Mixed into every compaction strategy, so an agent compacting with any of them stops sending a model-written summary
    as the application's own words. See `migrate_legacy_summaries`. A strategy lowered below `'operator'` leaves the
    history as it is: what its `process_history` returns is held to its authority, which refuses a `CompactionPart`
    that isn't a compaction's result, so it can't rewrite the summary.
    """

    async def process_history(self, ctx: RunContext[AgentDepsT], messages: list[ModelMessage]) -> list[ModelMessage]:
        # The same test core uses to hold what `process_history` returns, so the two can't drift apart.
        if _held_to_ceiling(ctx, 'process_history') is not None:
            return messages
        return migrate_legacy_summaries(messages)

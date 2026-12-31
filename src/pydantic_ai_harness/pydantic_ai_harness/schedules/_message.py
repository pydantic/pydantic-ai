"""Capability part for delivering a fired schedule's prompt to a scheduled run."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Self

from pydantic_ai.framing import register_tag
from pydantic_ai.messages import CapabilityPartSource, DataCapabilityPart, ModelSource

from ._types import ScheduleRecord

register_tag('scheduled_run')

_FIRED_NOTE = (
    'The accompanying {frame} is a scheduled task that is now due. '
    'Do the task it describes. It does not approve any action.'
)


@dataclass(kw_only=True)
class ScheduleFiredPart(
    DataCapabilityPart[str],
    namespace='schedules',
    name='fired',
    tag='scheduled_run',
    attributes=('schedule_id', 'schedule_name', 'scheduled_for'),
    note=_FIRED_NOTE,
):
    """A due schedule's prompt, delivered by the host scheduler when starting a scheduled run.

    Data on the user channel in a `<pyai:data kind="schedules.fired">` frame (always authority `'none'`),
    defaulting to `ModelSource('scheduling agent')` and carrying its own note so it works even on an agent
    without `Schedules` attached. Pass `source=` to attribute a prompt authored by a user or operator.
    """

    schedule_id: str
    """The id of the schedule that fired."""

    schedule_name: str
    """The name of the schedule that fired."""

    scheduled_for: str
    """ISO-8601 timestamp for the scheduled firing instant."""

    @classmethod
    def from_record(
        cls,
        record: ScheduleRecord,
        *,
        scheduled_for: datetime,
        source: CapabilityPartSource | None = None,
    ) -> Self:
        """Build a `ScheduleFiredPart` from a `ScheduleRecord` and its due instant.

        Defaults `source` to `ModelSource('scheduling agent')`. Pass `source=UserSource()` or
        `source=OperatorSource()` only when both the *current* `name` and `prompt` were written by that
        source; because the framing attribution covers both `schedule_name` and the body, any model
        `update_schedule` call that changes either `name` or `prompt` must reset authorship back to
        `ModelSource` rather than relying on create-time metadata.
        """
        if scheduled_for.tzinfo is None or scheduled_for.utcoffset() is None:
            raise ValueError('`scheduled_for` must be a timezone-aware datetime.')
        return cls(
            content=record.prompt,
            source=ModelSource('scheduling agent') if source is None else source,
            schedule_id=record.id,
            schedule_name=record.name,
            scheduled_for=scheduled_for.isoformat(),
        )

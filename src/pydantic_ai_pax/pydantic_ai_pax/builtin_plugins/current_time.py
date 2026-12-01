"""Tell the model today's date in this machine's time zone.

The built-in `current_time` plugin: harness `AnnounceCurrentTime` in the local time zone. The date comes from the
request being sent, and when it changes during a conversation the new date is appended to the history, so the
cached prompt prefix stays as it was.
"""

import os
from collections.abc import Sequence
from datetime import datetime, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.announce_current_time import AnnounceCurrentTime
from pydantic_ai_pax.plugins import DepsT, NoSettings, Plugin


def local_zone() -> tzinfo:
    """This machine's time zone: by name where `TZ` or `/etc/localtime` gives one, else the current UTC offset."""
    if name := os.environ.get('TZ', '').removeprefix(':'):
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError):
            pass
    try:
        parts = Path('/etc/localtime').resolve(strict=True).parts
        return ZoneInfo('/'.join(parts[parts.index('zoneinfo') + 1 :]))
    except (OSError, ValueError, ZoneInfoNotFoundError):
        pass
    # Windows, or a system that copies the zone file instead of linking it: the offset, named as the system names it.
    zone = datetime.now().astimezone().tzinfo
    assert zone is not None, 'an aware datetime has a tzinfo'
    return zone


class CurrentTimePlugin(Plugin[NoSettings, DepsT]):
    """Harness `AnnounceCurrentTime` with this machine's time zone and the date, not the hour."""

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        return (AnnounceCurrentTime[DepsT](timezone=local_zone()),)

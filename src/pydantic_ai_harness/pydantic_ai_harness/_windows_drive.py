"""The Windows drives that are on the machine itself, for checks that must not look up a network share."""

from __future__ import annotations

import re

LOCAL_DRIVE = re.compile(r'([\\/]{2}[?.][\\/])?([a-z]:|volume\{[0-9a-f-]+\})?', re.IGNORECASE)
"""A Windows drive on the machine itself: a letter or volume, maybe with the extended-length prefix, or none.

The same allow-list as `_LOCAL_DRIVE` in `pydantic_ai.workspaces._host`, which `host_realpath` uses: any other drive,
such as a network share or a device path that may reach one, is not looked up. Either separator is accepted, so a
drive written with `/` is recognised as well.
"""

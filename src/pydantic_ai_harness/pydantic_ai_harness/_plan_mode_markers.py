"""Marker a harness tool carries when `PlanMode` should deny it, so the tool needn't import `plan_mode`.

A leaf module: a capability marks its tool here, and `PlanMode` denies a marked tool without importing that capability.
"""

from __future__ import annotations

DENIED_IN_PLAN_MODE_METADATA_KEY = 'denied_in_plan_mode'
"""Set in a tool's `metadata` to what it does, as a plural noun phrase (`'AWS CLI commands'`), for `PlanMode` to deny.

`PlanMode`'s denial reads "Plan mode is active: <value> are disabled until the user approves the plan."
"""

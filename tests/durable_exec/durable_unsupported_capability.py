"""A capability that declares it doesn't support durable execution, shared by the deprecated wrappers' refusal tests."""

from __future__ import annotations

from typing import Any

from pydantic_ai.capabilities import AbstractCapability

DURABLE_UNSUPPORTED_REASON = 'it holds live state that a replay cannot restore'


class DurableUnsupportedCapability(AbstractCapability[Any]):
    _durable_unsupported_reason = DURABLE_UNSUPPORTED_REASON

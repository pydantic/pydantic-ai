"""Leaf helper for walking nested `CombinedCapability` and `WrapperCapability` trees."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TypeVar

from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, WrapperCapability

_T = TypeVar('_T')


def capabilities_of_type(capabilities: Iterable[AbstractCapability[Any]], cls: type[_T]) -> list[_T]:
    """Every unique capability inside `capabilities` matching `cls`, walking combinations and wrappers once."""
    found: list[_T] = []
    seen: set[int] = set()

    def walk(capability: AbstractCapability[Any]) -> None:
        key = id(capability)
        if key in seen:
            return
        seen.add(key)
        if isinstance(capability, cls):
            found.append(capability)
        if isinstance(capability, CombinedCapability):
            for child in capability.capabilities:
                walk(child)
        elif isinstance(capability, WrapperCapability):
            walk(capability.wrapped)

    for capability in capabilities:
        walk(capability)
    return found

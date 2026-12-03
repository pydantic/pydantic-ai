"""Leaf helper for walking nested `CombinedCapability` and `WrapperCapability` trees."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TypeVar

from pydantic_ai.capabilities import AbstractCapability, WrapperCapability

_T = TypeVar('_T')


def capabilities_of_type(capabilities: Iterable[AbstractCapability[Any]], cls: type[_T]) -> list[_T]:
    """Every capability inside `capabilities` matching `cls`, walking `CombinedCapability` and `WrapperCapability`."""
    found: list[_T] = []

    def visit(capability: AbstractCapability[Any]) -> None:
        if isinstance(capability, cls):
            found.append(capability)
        elif isinstance(capability, WrapperCapability):
            capability.wrapped.apply(visit)

    for capability in capabilities:
        capability.apply(visit)
    return found

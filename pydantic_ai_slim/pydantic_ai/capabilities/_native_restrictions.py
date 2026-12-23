from __future__ import annotations

from typing import TypeAlias

NativeRestriction: TypeAlias = list[str] | int | None
"""The value of a field that narrows what a native tool may do, or `None` when it's unset."""


def same_restriction(first: NativeRestriction, second: NativeRestriction) -> bool:
    """Whether two values restrict the same. The order of domains, handles or tool names doesn't matter."""
    if isinstance(first, list) and isinstance(second, list):
        return set(first) == set(second)
    return first == second

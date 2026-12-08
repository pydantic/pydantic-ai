"""Shared tool-name matching helpers for harness capabilities."""

from __future__ import annotations


def tool_name_exposes(name: str, original: str) -> bool:
    """Whether `name` is `original`, or `original` with a prefix a wrapper added."""
    return name == original or name.endswith(f'_{original}')

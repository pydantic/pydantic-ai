"""Pax capabilities that only pass a tool's arguments on don't keep them off the pending `execute_tool` span."""

from __future__ import annotations

from typing import Any

import pytest

from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai_pax.builtin_plugins.herdr import _Reporting  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_pax.builtin_plugins.sandbox.computer_use import (
    _FullAccessComputerUse,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_pax.runtime.eager_timing import EagerTiming
from pydantic_ai_pax.runtime.permissions import (
    KeepDelegatesChecked,
    ToolHoldGuard,
    _SessionPermissions,  # pyright: ignore[reportPrivateUsage]
    session_permissions,
)
from pydantic_ai_pax.runtime.plugin_loading import LoadAuthoredPlugin
from pydantic_ai_pax.runtime.speculative_mode import ShowSandboxCalls

PASS_THROUGH: list[type[AbstractCapability[Any]]] = [
    EagerTiming,
    KeepDelegatesChecked,
    LoadAuthoredPlugin,
    ShowSandboxCalls,
    ToolHoldGuard,
    _Reporting,
    _SessionPermissions,
]


def _predicates(capability: AbstractCapability[Any]) -> tuple[bool, bool]:
    return (
        capability._can_change_executed_args,  # pyright: ignore[reportPrivateUsage]
        capability._can_change_validated_args,  # pyright: ignore[reportPrivateUsage]
    )


@pytest.mark.parametrize('cls', PASS_THROUGH)
def test_pass_through_capability_cannot_change_the_arguments(cls: type[AbstractCapability[Any]]) -> None:
    """A unit test: most of these need a running terminal session, and only their class decides the answer."""
    assert _predicates(cls.__new__(cls)) == (False, False)

    async def wrap_tool_execute(*args: object, **kwargs: object) -> object: ...  # pragma: no cover

    subclass = type('Rewrites', (cls,), {'wrap_tool_execute': wrap_tool_execute})
    assert _predicates(subclass.__new__(subclass)) == (True, False)


def test_the_session_permissions_cannot_change_the_arguments_though_they_review_calls() -> None:
    permissions = session_permissions(lambda: 'auto')[0]

    assert permissions.review is not None
    assert _predicates(permissions) == (False, False)


def test_full_access_computer_use_answers_for_what_it_wraps() -> None:
    plain = _FullAccessComputerUse(wrapped=Capability(), full_access=lambda: True)
    assert _predicates(plain) == (False, False)

    async def before_tool_execute(*args: object, **kwargs: object) -> object: ...  # pragma: no cover

    rewrites = type('Rewrites', (Capability,), {'before_tool_execute': before_tool_execute})()
    assert _predicates(_FullAccessComputerUse(wrapped=rewrites, full_access=lambda: True)) == (True, False)

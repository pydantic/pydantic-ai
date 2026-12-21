"""Internal mixin for capabilities that run a post-resolution check right after `for_run`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.messages import ModelMessage


class _PostResolutionGuard(ABC):
    """Nominal private mixin for internal capabilities checked right after `for_run` resolves all capabilities.

    Lives in a private module and is not re-exported from `pydantic_ai.capabilities`. Runs in `Agent._prepare_run`
    before `loaded_capability_ids` is seeded or any lifecycle hook (`wrap_run`, `before_run`) runs. Nominal (not a
    structural `Protocol`) so no user capability can opt in by accident.
    """

    @abstractmethod
    def check_resolved(
        self,
        capabilities: Mapping[str, AbstractCapability[Any]],
        messages: list[ModelMessage],
    ) -> bool:
        """Validate or strip `messages` against the resolved `capabilities`; return whether `messages` changed."""
        ...


def run_post_resolution_checks(
    capabilities: Mapping[str, AbstractCapability[Any]],
    state_messages: list[ModelMessage],
    message_history: Sequence[ModelMessage] | None,
) -> Sequence[ModelMessage] | None:
    """Run internal `_PostResolutionGuard` capabilities once `for_run` has settled `capabilities`, before active state or lifecycle hooks.

    Returns an independent snapshot of `state_messages` only when a guard actually stripped parts from it;
    otherwise returns `message_history` unchanged so runs with no stripped parts keep their exact snapshot.
    """
    stripped = False
    for capability in capabilities.values():
        if isinstance(capability, _PostResolutionGuard):
            stripped = capability.check_resolved(capabilities, state_messages) or stripped
    return list(state_messages) if stripped else message_history

"""Internal base class for capabilities that run a post-resolution check right after `for_run`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tools import AgentDepsT


class PostResolutionGuard(AbstractCapability[AgentDepsT], ABC):
    """Nominal private base for internal capabilities checked right after `for_run` resolves all capabilities.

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

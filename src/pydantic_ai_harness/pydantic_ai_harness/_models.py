"""Private helpers for narrowing a run's model and finding its instrumentation."""

from __future__ import annotations

from typing import Any, Literal

from typing_extensions import TypeIs

from pydantic_ai.capabilities import AbstractCapability, Instrumentation, WrapperCapability
from pydantic_ai.models import Model
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.tools import AgentDepsT, RunContext


def is_request_response_model(model: object) -> TypeIs[Model[Any]]:
    """Whether `model` is a request-response `Model` a nested agent can run on, keeping its client type."""
    return isinstance(model, Model)


def host_instrumentation(ctx: RunContext[AgentDepsT]) -> InstrumentationSettings | Literal[False]:
    """The instrumentation of the host run, for a nested agent run to reuse as it is.

    The last `Instrumentation` capability in application order instruments the host run; a resolved capability
    function's one is visited inside its wrapper. Without one the nested run stays uninstrumented, rather than fall
    back to global defaults the host run didn't use.
    """
    found: InstrumentationSettings | Literal[False] = False

    def select(capability: AbstractCapability[AgentDepsT]) -> None:
        nonlocal found
        while isinstance(capability, WrapperCapability):
            capability = capability.wrapped
        if isinstance(capability, Instrumentation):
            found = capability.settings

    if ctx.root_capability is not None:
        ctx.root_capability.apply(select)
    return found

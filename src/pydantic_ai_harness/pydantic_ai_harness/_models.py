"""Private helpers for narrowing a run's model and finding its instrumentation."""

from __future__ import annotations

from typing import Any, Literal

from typing_extensions import TypeIs

from pydantic_ai.capabilities._internal_agent import run_instrumentation
from pydantic_ai.models import Model
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.tools import AgentDepsT, RunContext


def is_request_response_model(model: object) -> TypeIs[Model[Any]]:
    """Whether `model` is a request-response `Model` a nested agent can run on, keeping its client type."""
    return isinstance(model, Model)


def host_instrumentation(ctx: RunContext[AgentDepsT]) -> InstrumentationSettings | Literal[False]:
    """The instrumentation of the host run, for a nested agent run to reuse as it is.

    The last `Instrumentation` capability in application order instruments the host run (see core's
    `run_instrumentation`). Without one the nested run stays uninstrumented, rather than fall back to global
    defaults the host run didn't use.
    """
    return run_instrumentation(ctx) or False

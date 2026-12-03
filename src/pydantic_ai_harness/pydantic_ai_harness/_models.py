"""Private helpers for narrowing a run's model and its settings."""

from __future__ import annotations

from typing import Any

from typing_extensions import TypeIs

from pydantic_ai.models import Model
from pydantic_ai.realtime.settings import RealtimeModelSettings
from pydantic_ai.settings import ModelSettings

_REALTIME_ONLY_KEYS = frozenset(RealtimeModelSettings.__annotations__) - frozenset(ModelSettings.__annotations__)


def is_request_response_model(model: object) -> TypeIs[Model[Any]]:
    """Whether `model` is a request-response `Model` a nested agent can run on, keeping its client type."""
    return isinstance(model, Model)


def is_request_settings(settings: ModelSettings | RealtimeModelSettings) -> TypeIs[ModelSettings]:
    """Whether a run's resolved settings are for request-response models, with provider keys kept.

    Only a realtime session's settings carry keys `ModelSettings` doesn't declare.
    """
    return not (settings.keys() & _REALTIME_ONLY_KEYS)

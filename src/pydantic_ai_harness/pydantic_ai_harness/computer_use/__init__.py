"""Let an agent see and control a screen: the `ComputerUse` capability and the protocols a screen implements."""

from pydantic_ai_harness.computer_use._capability import ComputerUse
from pydantic_ai_harness.computer_use._events import COMPUTER_USE_EVENTS, ActionsPerformedEvent, DisplayRestartedEvent
from pydantic_ai_harness.computer_use._protocol import (
    Display,
    DisplayAction,
    SupportsCursorPosition,
    SupportsDisplay,
    SupportsZoom,
    UnsupportedActionError,
)

__all__ = [
    'COMPUTER_USE_EVENTS',
    'ActionsPerformedEvent',
    'ComputerUse',
    'Display',
    'DisplayAction',
    'DisplayRestartedEvent',
    'SupportsCursorPosition',
    'SupportsDisplay',
    'SupportsZoom',
    'UnsupportedActionError',
]

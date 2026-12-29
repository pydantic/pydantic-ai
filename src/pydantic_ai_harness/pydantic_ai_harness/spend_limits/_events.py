"""Events emitted by spend tracking."""

from dataclasses import dataclass
from decimal import Decimal

from pydantic_ai import CapabilityEvent
from pydantic_ai.usage import RequestUsage

SPEND_LIMITS_EVENTS = 'spend_limits'


@dataclass(frozen=True, kw_only=True)
class SpendBudgetStatus:
    """Serializable budget status included in a `SpendRecordedEvent`."""

    name: str
    window: str
    usd_limit: Decimal | None
    token_limit: int | None
    key: str
    spent_usd: Decimal
    spent_tokens: int
    requests: int
    unpriced_requests: int
    remaining_usd: Decimal | None
    remaining_tokens: int | None
    warning: bool
    exhausted: bool


@dataclass(kw_only=True)
class SpendRecordedEvent(CapabilityEvent, namespace=SPEND_LIMITS_EVENTS, name='recorded', dispatch='immediate'):
    """A model response was recorded against the configured spend windows.

    Dispatched immediately so listeners receive the event even when the response is about to fail the run
    (for example under `on_unpriced='raise'`).
    """

    model: str | None
    usage: RequestUsage
    usd: Decimal
    priced: bool
    budgets: tuple[SpendBudgetStatus, ...]
    failed_attempt: bool = False
    """Whether this is a response a `FallbackModel` or the `ModelFallback` capability rejected, not one the agent acted on.

    Such a response was billed, so it is recorded with its own event; `model`, `provider_name` and `usage` are the attempt's.
    """
    provider_name: str | None = None
    """The provider that served the response, or `None` when it isn't known.

    A rejected attempt's event has the provider recorded for the attempt.
    """

"""What to raise once every capability was deactivated and some `on_deactivate` raised."""

from __future__ import annotations

from collections.abc import Sequence


def raise_deactivation_errors(errors: Sequence[Exception]) -> None:
    """Raise what `on_deactivate` raised once all were called: one error as is, several as an `ExceptionGroup`."""
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise ExceptionGroup('`on_deactivate` failed', list(errors))

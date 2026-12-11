"""The end user the active run is for, so a run it starts can inherit it."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

__all__ = ('USER_ID_VAR', 'bind_user_id', 'resolve_user_id', 'swap_user_id')

_active: ContextVar[str | None] = ContextVar('pydantic_ai.run_user_id', default=None)

USER_ID_VAR = _active
"""The variable `bind_user_id` sets, for code that copies context variables between tasks and must leave it alone."""


def resolve_user_id(user_id: str | None) -> str | None:
    """The run's `user_id`: the explicit one, else the one inherited from the run active in this context."""
    return user_id if user_id is not None else _active.get()


@contextmanager
def bind_user_id(user_id: str | None) -> Generator[None]:
    """Make `user_id` what a run started in this context inherits, until the block exits."""
    if _active.get() == user_id:
        # Nothing to change, so nothing to reset: a durable engine can close the block from another context.
        yield
        return
    token = _active.set(user_id)
    try:
        yield
    finally:
        _active.reset(token)


def swap_user_id(user_id: str | None) -> str | None:
    """Make `user_id` what a run started in this context inherits, and return the one it replaced.

    For a scope that can be closed in a different `Context` than it was entered in, where `bind_user_id`'s `reset`
    raises: restore by swapping the returned value back in.
    """
    previous = _active.get()
    _active.set(user_id)
    return previous

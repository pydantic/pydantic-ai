"""A durable unit's view of the run's usage, which also records what the unit writes through it.

A durable execution engine can skip a unit's body on replay, so whatever the body added to `ctx.usage` has to be
recorded in the unit's result. An end-minus-start difference on the run's `RunUsage` can't say what that was, as
concurrent units write to the same object. So the unit gets a view of it as `ctx.usage`: reads and writes reach the
run's own object, and each write is also added to the view's ledger. The view travels wherever the body passes it, into
`usage=ctx.usage` delegates and isolated contexts alike.
"""

from __future__ import annotations

import itertools
import uuid
import weakref
from copy import deepcopy
from decimal import Decimal

from .usage import RequestUsage, RunUsage


class UsageView(RunUsage):
    """The `parent` usage itself (it shares its `__dict__`), recording in `spent` what's written through it.

    A copy, a pickle or a sum of a view is a plain `RunUsage`, detached from the run.
    """

    __slots__ = ('parent', 'spent')

    parent: RunUsage | None
    spent: RunUsage

    def __init__(self, parent: RunUsage | None = None, *, details: dict[str, int] | None = None, **fields: object):
        # `parent` is `None` only for `dataclasses.replace(view)`, which builds a detached instance from the fields.
        object.__setattr__(self, 'parent', parent)
        object.__setattr__(self, 'spent', RunUsage())
        if parent is None:
            super().__init__(details=details, **fields)
        else:
            object.__setattr__(self, '__dict__', parent.__dict__)

    def __setattr__(self, name: str, value: object) -> None:
        parent = self.parent
        if parent is None:
            object.__setattr__(self, name, value)
            return
        old: object = getattr(parent, name, None)
        old_details = parent.details.copy()
        setattr(parent, name, value)
        if name == 'details':
            after = parent.details
            for key in {*old_details, *after}:
                change = after.get(key, 0) - old_details.get(key, 0)
                self.spent.details[key] = self.spent.details.get(key, 0) + change
        elif isinstance(value, Decimal):
            previous = old if isinstance(old, Decimal) else Decimal(0)
            if value != old:
                self.spent.cost = (self.spent.cost or Decimal(0)) + value - previous
        elif isinstance(value, int | float):
            previous = old if isinstance(old, int | float) else 0
            setattr(self.spent, name, getattr(self.spent, name, 0) + value - previous)

    def incr(self, incr_usage: RunUsage | RequestUsage) -> None:
        if self.parent is None:
            super().incr(incr_usage)  # usage-attribution: ok, a detached instance
            return
        self.spent.incr(incr_usage)  # usage-attribution: ok, the ledger of a write passed through below
        self.parent.incr(incr_usage)  # usage-attribution: ok, a view passing a write through

    def __copy__(self) -> RunUsage:
        plain = RunUsage()
        plain.__dict__.update(self.__dict__)
        plain.details = self.details.copy()
        return plain

    def __deepcopy__(self, memo: dict[int, object]) -> RunUsage:
        plain = self.__copy__()
        plain.__dict__.update(deepcopy(plain.__dict__, memo))
        return plain

    def __reduce__(self) -> tuple[type[RunUsage], tuple[()], dict[str, object]]:
        return RunUsage, (), self.__copy__().__dict__

    def __eq__(self, value: object, /) -> bool:
        return self.__copy__() == (value.__copy__() if isinstance(value, UsageView) else value)

    def __repr__(self) -> str:
        return repr(self.__copy__())


def root_usage(usage: RunUsage) -> RunUsage:
    """The run's own usage object behind `usage`, which a durable unit may hold a view of.

    Key anything kept beside a usage object, like what's in flight against it, by this object's `id`.
    """
    while isinstance(usage, UsageView) and usage.parent is not None:
        usage = usage.parent
    return usage


# The tokens are recorded in unit results, which another process can load, hence the per-process prefix. It's drawn at
# import, and then counted, as drawing randomness isn't allowed in every engine's workflow code.
_PROCESS = uuid.uuid4().hex
_counter = itertools.count()

# Kept beside the objects, not on them: `RunUsage` compares, prints and counts whatever is in its `__dict__`.
# Each entry is dropped when its object is collected.
_homes: dict[int, tuple[weakref.ref[RunUsage], str]] = {}


def mark_home(usage: RunUsage) -> str:
    """The token that names `usage`'s root object, assigning one if it has none."""
    usage = root_usage(usage)
    if (token := home_of(usage)) is None:
        key = id(usage)
        token = f'{_PROCESS}-{next(_counter)}'
        _homes[key] = (weakref.ref(usage, lambda _: _homes.pop(key, None)), token)
    return token


def home_of(usage: RunUsage) -> str | None:
    """The token that names `usage`'s root object, or `None` if it was never given one."""
    usage = root_usage(usage)
    marked = _homes.get(id(usage))
    return marked[1] if marked is not None and marked[0]() is usage else None

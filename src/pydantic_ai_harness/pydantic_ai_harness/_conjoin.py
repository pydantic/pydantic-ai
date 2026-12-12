"""Private helpers for capabilities that combine by conjunction, so that adding one only ever narrows.

`FileSystem` and `Shell` declare a default `id`, so two on one agent are one capability. Their
restrictions must all hold, whatever order they were listed in: an allowlist intersects, a denylist
unions, a limit takes the smaller value.

A list that adds up (denied commands, read-only patterns) counts as each instance applies it, defaults
included, since adding to it can only narrow. An allowlist, the tools and the limits count only when an
instance *states* them, so that `Shell(allowed_commands=['pytest'])` beside `Coder()` narrows the commands
without also cutting `Coder`'s timeout to `Shell`'s default. A field is stated when the constructor was passed
it, whatever its value, as `RecordsStated` records. The few defaults that restrict but take no marker
(`root_dir=None`, `allow_interactive=False`) conjoin as the value they mean, which can only narrow.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import MISSING, Field
from typing import Any, ClassVar, Self, TypeVar, overload

from pydantic_ai.exceptions import UserError

T = TypeVar('T')
K = TypeVar('K', bound=Hashable)
V = TypeVar('V')
N = TypeVar('N', int, float)
R = TypeVar('R', bound='RecordsStated')


class RecordsStated:
    """A mixin for a dataclass capability that records which fields its constructor was passed.

    Recorded in `__new__`, which receives the constructor's arguments, so the dataclass `__init__` and its
    signature stay as they are. The record is a plain attribute, not a field, so it is not in `repr`,
    equality, the agent spec or its schema. A field assigned after construction counts as stated too; the
    class's own `__post_init__` calls this one last, so what it resolves itself does not. `copy` and `deepcopy`
    keep it. `dataclasses.replace()` and `from_spec` call the constructor, so they record what they pass:
    `from_spec` the spec's own arguments, and `replace()` every field, so a `replace()`d copy counts every
    field as stated, on every Python version.
    """

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    _stated: frozenset[str]

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        instance = super().__new__(cls)
        instance._stated = frozenset(kwargs) | cls._stated_positionally(len(args))
        return instance

    @classmethod
    def _stated_positionally(cls, count: int) -> frozenset[str]:
        """The fields the first `count` positional arguments of the constructor set.

        They are bound by the parameters of the class's own `__init__`, which a subclass may have redeclared. When
        those can't be read (`*args`, or an `__init__` that isn't Python), every field counts as stated, so
        combining keeps the narrower value of each rather than letting the others widen one it may have set.
        """
        if not count:
            return frozenset()
        code = getattr(cls.__init__, '__code__', None)
        parameters = code.co_varnames[1 : code.co_argcount] if code is not None else ()
        if code is None or code.co_flags & inspect.CO_VARARGS or count > len(parameters):
            return frozenset(name for name, field in cls.__dataclass_fields__.items() if field.init)
        return frozenset(parameters[:count])

    def __post_init__(self) -> None:
        """Mark construction done: a field assigned from now on counts as stated."""
        object.__setattr__(self, '_constructed', True)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name in self.__dataclass_fields__ and self.__dict__.get('_constructed'):
            object.__setattr__(self, '_stated', self._stated | {name})

    @staticmethod
    def _stated_values(capabilities: Iterable[R], name: str, get: Callable[[R], T]) -> list[T]:
        """The values `get` reads of field `name`, from those of `capabilities` that were passed it, in order.

        The record is keyed by the field's name, and `get` reads the field itself, so the value keeps its type.
        """
        return [get(capability) for capability in capabilities if name in capability._stated]

    @overload
    @classmethod
    def _smallest(cls, capabilities: Sequence[R], name: str, get: Callable[[R], N]) -> N: ...

    @overload
    @classmethod
    def _smallest(cls, capabilities: Sequence[R], name: str, get: Callable[[R], N | None]) -> N | None: ...

    @classmethod
    def _smallest(cls, capabilities: Sequence[R], name: str, get: Callable[[R], N | None]) -> N | None:
        """The smallest stated value of field `name`, `None` meaning unbounded; the class default when none is."""
        given = cls._stated_values(capabilities, name, get)
        bounded = [value for value in given if value is not None]
        if bounded:
            return min(bounded)
        default = cls.__dataclass_fields__[name].default
        assert default is not MISSING, f'`{cls.__name__}.{name}` needs a default to fall back on'
        return None if given else default

    @classmethod
    def _stated_or_own_tools(
        cls, capabilities: Sequence[R], get: Callable[[R], Sequence[str]], *, owner: str
    ) -> Sequence[str]:
        """The tools every one of `capabilities` registers, as those that state `tools` say, else as each one's own.

        An instance that leaves `tools` unstated has its class's default, which a subclass may restrict, so the
        combination doesn't fall back to the full set when none states them.
        """
        stated = intersection(
            cls._stated_values(capabilities, 'tools', get), owner=owner, field='tools', empty_means_all=False
        )
        if stated is not None:
            return stated
        # Only instances of one class combine, so those that leave `tools` unstated all have its default.
        return get(capabilities[0])


C = TypeVar('C', bound=RecordsStated)


def state_all(capability: C) -> C:
    """Count every field of `capability` as stated, defaults included, and return it.

    For a packaged harness's own instance: its defaults are part of what it promises, so an instance added
    beside it must not drop them by leaving the same fields unset.
    """
    capability._stated = frozenset(capability.__dataclass_fields__)  # pyright: ignore[reportPrivateUsage]
    return capability


def union(lists: Iterable[Sequence[str]]) -> list[str]:
    """Every entry of every list, in first-seen order."""
    return list(dict.fromkeys(entry for entries in lists for entry in entries))


def intersection(
    lists: Sequence[Sequence[str]], *, owner: str, field: str, empty_means_all: bool = True
) -> list[str] | None:
    """The entries every list has, in the first one's order; `None` when there is nothing to intersect.

    With `empty_means_all`, an empty list states no restriction and drops out. Raises when the lists that
    take part share no entry, since an empty result would read as "no restriction" (or register nothing)
    rather than as the contradiction it is.
    """
    taking_part = [list(entries) for entries in lists if entries or not empty_means_all]
    if not taking_part:
        return None
    common = [entry for entry in taking_part[0] if all(entry in entries for entries in taking_part[1:])]
    if not common and any(taking_part):
        raise UserError(
            f'These `{owner}` capabilities share an id, so every one of their `{field}` lists applies, but no entry '
            f'is in all of them: {", ".join(map(repr, taking_part))}. State one list, or give each `{owner}` its '
            'own `id` to keep them apart.'
        )
    return common


def merged_mapping(
    mappings: Iterable[Mapping[K, V] | None], *, owner: str, field: str, show: Callable[[K], Any] = repr
) -> dict[K, V] | None:
    """The union of the stated mappings; raises when two give one key different values."""
    merged: dict[K, V] | None = None
    for mapping in mappings:
        if mapping is None:
            continue
        merged = {} if merged is None else merged
        for key, value in mapping.items():
            if key in merged and merged[key] != value:
                raise UserError(
                    f'These `{owner}` capabilities share an id, but give `{field}` {show(key)} different values. '
                    f'State it once, or give each `{owner}` its own `id` to keep them apart.'
                )
            merged[key] = value
    return merged


def agreed(values: Sequence[T | None], *, owner: str, field: str) -> T | None:
    """The one stated non-`None` value; raises when two differ."""
    given = list(dict.fromkeys(value for value in values if value is not None))
    if len(given) > 1:
        raise UserError(
            f'These `{owner}` capabilities share an id, but disagree on `{field}` ({", ".join(map(repr, given))}). '
            f'State it once, or give each `{owner}` its own `id` to keep them apart.'
        )
    return given[0] if given else None

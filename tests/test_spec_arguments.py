"""Tests that an agent spec's capability arguments are validated against the parameters its published schema describes.

Not VCR tests: loading a spec builds capabilities locally, with no model request involved.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Dict, Literal  # noqa: UP035

import pytest
from pydantic import BaseModel, Field, PydanticUserError
from typing_extensions import TypedDict

from pydantic_ai import Agent, Tool
from pydantic_ai._template import validate_from_spec_args
from pydantic_ai.capabilities import WebFetch
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.exceptions import UserError

if TYPE_CHECKING:
    from decimal import Decimal as _OnlyForTypeChecking


class _Settings(BaseModel):
    depth: int


@dataclass
class _Options:
    depth: int


class _Limits(TypedDict):
    depth: int


class _NoSchema:
    """A type Pydantic can't build a validator for."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        raise PydanticUserError('no schema for this type', code='schema-for-unknown-type')


@dataclass
class _Flags(AbstractCapability[Any]):
    """Loaded through the default `from_spec`, so its `__init__` is what the schema publishes."""

    flag: bool = False
    vision: bool | Literal['auto'] = True
    described: Annotated[bool, Field(description='A described flag.')] = False
    switches: list[bool] = field(default_factory=list[bool])
    named_switches: Dict[str, bool] = field(default_factory=dict[str, bool])  # noqa: UP006
    counts: tuple[int, ...] = ()
    count: int = 1
    ratio: float = 1.0
    label: str = ''


@dataclass
class _Structured(AbstractCapability[Any]):
    received: dict[str, Any] = field(default_factory=dict[str, Any])

    @classmethod
    def from_spec(
        cls,
        settings: _Settings | None = None,
        options: _Options | None = None,
        anything: Any = None,
        untyped=None,  # pyright: ignore[reportMissingParameterType,reportUnknownParameterType]
        callback: Callable[[], None] | None = None,
        opaque: _NoSchema | None = None,
    ) -> '_Structured':
        return cls(
            received={
                'settings': settings,
                'options': options,
                'anything': anything,
                'untyped': untyped,
                'callback': callback,
                'opaque': opaque,
            }
        )


@dataclass
class _DirectlyStructured(AbstractCapability[Any]):
    """Takes a model, a dataclass and a `TypedDict` directly, not in an optional union."""

    received: dict[str, Any] = field(default_factory=dict[str, Any])

    @classmethod
    def from_spec(cls, settings: _Settings, options: _Options, limits: _Limits) -> '_DirectlyStructured':
        return cls(received={'settings': settings, 'options': options, 'limits': limits})


@dataclass
class _Variadic(AbstractCapability[Any]):
    @classmethod
    def from_spec(cls, flag: bool = False, *rest: bool, **metadata: Any) -> '_Variadic':
        return cls()  # pragma: no cover


@dataclass
class _Checked(AbstractCapability[Any]):
    @classmethod
    def from_spec(cls, size: int = 1) -> '_Checked':
        if not isinstance(size, int):
            raise UserError('`size` must be a whole number')
        return cls()  # pragma: no cover


@dataclass
class _Fragile(AbstractCapability[Any]):
    size: int = 1

    @classmethod
    def from_spec(cls, size: int = 1) -> '_Fragile':
        if size < 1:
            return cls()  # pragma: no cover
        return cls(size=size)


@dataclass
class _Unresolved(AbstractCapability[Any]):
    received: Any = None

    @classmethod
    def from_spec(cls, value: '_OnlyForTypeChecking | None' = None) -> '_Unresolved':
        return cls(received=value)


def _load(cls: type[AbstractCapability[Any]], arguments: Any) -> Any:
    agent = Agent.from_spec(
        {'model': 'test', 'capabilities': [{cls.__name__: arguments}]},
        custom_capability_types=[cls],
    )
    return next(c for c in agent.root_capability.capabilities if isinstance(c, cls))


@pytest.mark.parametrize(
    ('arguments', 'parameter'),
    [
        ({'flag': 'false'}, 'flag'),
        ({'flag': 1}, 'flag'),
        ({'vision': 'false'}, 'vision'),
        ({'described': 'false'}, 'described'),
        ({'switches': ['false']}, 'switches'),
        ({'named_switches': {'a': 'true'}}, 'named_switches'),
        ('false', 'flag'),
    ],
)
def test_a_bool_is_strict(arguments: Any, parameter: str) -> None:
    """A quoted or numeric value for a `bool` is refused, naming the parameter, wherever the `bool` sits in the hint."""
    with pytest.raises(ValueError, match=f"Failed to instantiate capability '_Flags'.*invalid value for `{parameter}`"):
        _load(_Flags, arguments)


def test_valid_values_load_and_numbers_are_lax() -> None:
    """Booleans load as given, and a number of another numeric type is converted, as JSON Schema allows."""
    capability = _load(
        _Flags,
        {
            'flag': True,
            'vision': 'auto',
            'described': True,
            'switches': [True, False],
            'named_switches': {'a': False},
            'counts': [1, 2.0],
            'count': 3.0,
            'ratio': 2,
            'label': 'text',
        },
    )
    assert capability.flag is True
    assert capability.vision == 'auto'
    assert capability.described is True
    assert capability.switches == [True, False]
    assert capability.named_switches == {'a': False}
    assert capability.counts == (1, 2)
    assert capability.count == 3 and isinstance(capability.count, int)
    assert capability.ratio == 2.0 and isinstance(capability.ratio, float)
    assert capability.label == 'text'


def test_a_default_from_spec_capability_is_validated() -> None:
    """A built-in capability using the default `from_spec` is checked against its `__init__`, as its schema is."""
    with pytest.raises(ValueError, match='invalid value for `enable_citations`'):
        Agent.from_spec({'model': 'test', 'capabilities': [{'WebFetch': {'enable_citations': 'false'}}]})
    agent = Agent.from_spec({'model': 'test', 'capabilities': [{'WebFetch': {'enable_citations': False}}]})
    [web_fetch] = [c for c in agent.root_capability.capabilities if isinstance(c, WebFetch)]
    assert web_fetch.enable_citations is False


def _callback() -> None:
    pass  # pragma: no cover


def test_a_structured_value_is_checked_but_passed_on_as_given() -> None:
    """A value for a model or dataclass parameter is validated, but `from_spec` still gets the data it was given."""
    capability = _load(
        _Structured,
        {
            'settings': {'depth': 1},
            'options': {'depth': 2},
            'anything': 'false',
            'untyped': 'false',
            'callback': _callback,
            'opaque': 'anything',
        },
    )
    assert capability.received == {
        'settings': {'depth': 1},
        'options': {'depth': 2},
        'anything': 'false',
        'untyped': 'false',
        'callback': _callback,
        'opaque': 'anything',
    }

    with pytest.raises(ValueError, match='invalid value for `settings`'):
        _load(_Structured, {'settings': {'depth': 'deep'}})
    with pytest.raises(ValueError, match='invalid value for `options`'):
        _load(_Structured, {'options': {'depth': 'deep'}})
    with pytest.raises(ValueError, match='invalid value for `callback`'):
        _load(_Structured, {'callback': 'not callable'})


def test_a_directly_structured_value_is_checked_but_passed_on_as_given() -> None:
    """A model, dataclass or `TypedDict` hint outside a union is validated too, though such a type sets its config."""
    given = {'settings': {'depth': 1}, 'options': {'depth': 2}, 'limits': {'depth': 3}}
    assert _load(_DirectlyStructured, given).received == given

    for name in given:
        with pytest.raises(ValueError, match=f'invalid value for `{name}`'):
            _load(_DirectlyStructured, {**given, name: {'depth': 'deep'}})


def test_keywords_for_a_var_keyword_parameter_are_passed_on() -> None:
    """A keyword that goes to `**kwargs` isn't checked against a hint, even one that names a `*args` or `return`."""
    metadata = {'rest': 'text', 'metadata': 'text', 'return': 'text'}
    assert validate_from_spec_args(_Variadic, (), metadata, {}) == ((), metadata)
    # The named parameter is still checked, so the hints did resolve.
    with pytest.raises(ValueError, match='invalid value for `flag`'):
        validate_from_spec_args(_Variadic, (), {'flag': 'false', **metadata}, {})


@pytest.mark.parametrize('capability', ['WebFetch', 'WebSearch'])
def test_a_hint_pydantic_cant_build_as_a_whole_is_checked_by_member(capability: str) -> None:
    """`local` includes a generic `Tool[AgentDepsT]`, so its other members are validated one by one, `bool` strictly."""
    for invalid in (0, 1):
        with pytest.raises(ValueError, match='invalid value for `local`'):
            Agent.from_spec({'model': 'test', 'capabilities': [{capability: {'local': invalid}}]})
    Agent.from_spec({'model': 'test', 'capabilities': [{capability: {'local': True}}]})

    tool = Tool(_callback)
    _, kwargs = validate_from_spec_args(WebFetch, (), {'local': tool}, {})
    assert kwargs['local'] is tool


def test_a_capabilitys_own_argument_error_wins() -> None:
    """A capability that explains a bad argument itself keeps its message; a crash on the bad value doesn't."""
    with pytest.raises(ValueError, match='`size` must be a whole number'):
        _load(_Checked, {'size': 'big'})
    with pytest.raises(ValueError, match='invalid value for `size`'):
        _load(_Fragile, {'size': 'big'})
    with pytest.raises(ValueError, match='invalid value for `size`'):
        _load(_Fragile, {'size': 1.5})


def test_unresolved_hints_pass_arguments_on_as_given() -> None:
    """When the hints don't resolve, the schema lists the capability by name only, so nothing is validated."""
    assert _load(_Unresolved, {'value': 'false'}).received == 'false'


def test_positional_arguments_past_the_named_parameters_are_passed_on() -> None:
    """Values for a `*args` have no per-value hint, so they're passed on as given."""
    args, kwargs = validate_from_spec_args(_Variadic, (True, 'false', 2), {}, {})
    assert args == (True, 'false', 2)
    assert kwargs == {}
    # The named parameter is still checked, so the hints did resolve.
    with pytest.raises(ValueError, match='invalid value for `flag`'):
        validate_from_spec_args(_Variadic, ('false',), {}, {})

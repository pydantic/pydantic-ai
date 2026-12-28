"""Tests that an agent spec's capability arguments are validated against the parameters its published schema describes.

Not VCR tests: loading a spec builds capabilities locally, with no model request involved. They go through
`Agent.from_spec`, the path users take; `tests/test_template.py` tests the validation helper directly, and
`tests/test_capability_spec.py` the built-in capabilities' own spec loading.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Dict, Literal, TypeVar  # noqa: UP035

import pytest
from pydantic import BaseModel, Field, PydanticUserError
from typing_extensions import TypedDict

from pydantic_ai import Agent
from pydantic_ai.capabilities import Thinking, WebFetch, WebSearch
from pydantic_ai.capabilities.abstract import AbstractCapability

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
    received: dict[str, Any] = field(default_factory=dict[str, Any])

    @classmethod
    def from_spec(cls, flag: bool = False, *rest: bool, **metadata: Any) -> '_Variadic':
        return cls(received={'flag': flag, 'rest': rest, 'metadata': metadata})


@dataclass
class _Choice(AbstractCapability[Any]):
    mode: Literal['a', 'b'] = 'a'


@dataclass
class _FactoryBase(AbstractCapability[Any]):
    mode: str = ''

    @classmethod
    def from_spec(cls, mode: str = '') -> '_FactoryBase':
        return cls(mode=mode)


@dataclass
class _InheritsTheFactory(_FactoryBase):
    """Inherits `from_spec`, so a spec's arguments go to `mode: str`, not this dataclass's `enabled: bool`."""

    enabled: bool = False


@dataclass
class _Unresolved(AbstractCapability[Any]):
    received: Any = None

    @classmethod
    def from_spec(cls, value: '_OnlyForTypeChecking | None' = None) -> '_Unresolved':
        return cls(received=value)


CapT = TypeVar('CapT', bound=AbstractCapability[Any])


def _load(cls: type[CapT], arguments: Any) -> CapT:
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
        ('false', 'flag'),
    ],
)
def test_a_bool_is_strict(arguments: Any, parameter: str) -> None:
    """A quoted or numeric value for a `bool` is refused, naming the parameter, wherever the `bool` sits in the hint."""
    with pytest.raises(ValueError, match=f"Failed to instantiate capability '_Flags'.*invalid value for `{parameter}`"):
        _load(_Flags, arguments)


def test_valid_values_load_and_whole_numbers_convert() -> None:
    """Booleans load as given, an `int` into a `float` and a whole `float` into an `int`, as JSON Schema allows."""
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
    # Declared `int` and `float`, so check the runtime types too: a spec's `3.0` and `2` were converted.
    assert (capability.count, type(capability.count)) == (3, int)
    assert (capability.ratio, type(capability.ratio)) == (2.0, float)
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

    # A structured value that doesn't match is left to `from_spec`, which converts and checks such data itself.
    assert _load(_Structured, {'settings': {'depth': 'deep'}}).received['settings'] == {'depth': 'deep'}
    assert _load(_Structured, {'options': {'depth': 'deep'}}).received['options'] == {'depth': 'deep'}
    with pytest.raises(ValueError, match='invalid value for `callback`'):
        _load(_Structured, {'callback': 'not callable'})


def test_a_directly_structured_value_is_checked_but_passed_on_as_given() -> None:
    """A model, dataclass or `TypedDict` hint outside a union is handled the same, though it sets its own config."""
    given = {'settings': {'depth': 1}, 'options': {'depth': 2}, 'limits': {'depth': 3}}
    assert _load(_DirectlyStructured, given).received == given

    for name in given:
        invalid = {**given, name: {'depth': 'deep'}}
        assert _load(_DirectlyStructured, invalid).received == invalid


@pytest.mark.parametrize('capability', ['WebSearch', 'WebFetch', 'ImageGeneration'])
def test_a_quoted_bool_beside_a_native_tool_is_refused(capability: str) -> None:
    """A capability converts a mapping into its native tool itself, but a scalar can only be the `bool`."""
    with pytest.raises(ValueError, match='invalid value for `native`'):
        Agent.from_spec({'model': 'test', 'capabilities': [{capability: {'native': 'false'}}]})


def test_a_mismatch_in_a_container_is_left_to_the_capability() -> None:
    """A capability checks container arguments itself, with its own message, so a mismatch in one isn't refused here."""
    capability = _load(_Flags, {'switches': ['false'], 'named_switches': {'a': 'true'}})
    # Not the declared `list[bool]` and `dict[str, bool]`: that's the capability's to check.
    switches: Any = capability.switches
    named_switches: Any = capability.named_switches
    assert switches == ['false']
    assert named_switches == {'a': 'true'}
    with pytest.raises(ValueError, match='`dimensions` must contain exactly two integers'):
        Agent.from_spec(
            {'model': 'test', 'capabilities': [{'ImageGeneration': {'local': False, 'dimensions': [1280]}}]}
        )


def test_keywords_for_a_var_keyword_parameter_are_passed_on() -> None:
    """A keyword that goes to `**kwargs` isn't checked against a hint, even one that names a `*args` or `return`."""
    metadata = {'rest': 'text', 'metadata': 'text', 'return': 'text'}
    assert _load(_Variadic, metadata).received == {'flag': False, 'rest': (), 'metadata': metadata}
    # The named parameter is still checked, so the hints did resolve.
    with pytest.raises(ValueError, match='invalid value for `flag`'):
        _load(_Variadic, {'flag': 'false', **metadata})
    with pytest.raises(ValueError, match='invalid value for `flag`'):
        _load(_Variadic, 'false')


def test_a_hint_pydantic_cant_build_is_passed_on_as_given() -> None:
    """`local` includes a generic `Tool[AgentDepsT]`, which Pydantic can't build a validator for once it's needed."""
    for capability_type, local in ((WebFetch, True), (WebSearch, 'duckduckgo')):
        agent = Agent.from_spec({'model': 'test', 'capabilities': [{capability_type.__name__: {'local': local}}]})
        [loaded] = [c for c in agent.root_capability.capabilities if isinstance(c, capability_type)]
        assert loaded.get_toolset() is not None


def test_numeric_strings_booleans_and_fractions_are_refused_for_numbers() -> None:
    """A numeric string or a boolean is refused for a number, and a fraction for an `int`, as the schema does."""
    for arguments, parameter in (
        ({'count': '3'}, 'count'),
        ({'count': True}, 'count'),
        ({'count': 1.5}, 'count'),
        ({'ratio': '1.5'}, 'ratio'),
        ({'ratio': False}, 'ratio'),
    ):
        with pytest.raises(ValueError, match=f'invalid value for `{parameter}`'):
            _load(_Flags, arguments)


def test_literal_choices_alone_are_left_to_the_capability() -> None:
    """A `bool` beside `Literal` choices is still strict, but a hint of only choices is the capability's to check."""
    with pytest.raises(ValueError, match='invalid value for `effort`'):
        Agent.from_spec({'model': 'test', 'capabilities': [{'Thinking': {'effort': 'false'}}]})
    agent = Agent.from_spec({'model': 'test', 'capabilities': [{'Thinking': {'effort': 'high'}}]})
    [thinking] = [c for c in agent.root_capability.capabilities if isinstance(c, Thinking)]
    assert thinking.effort == 'high'

    # Not one of the declared choices: that's the capability's to check.
    mode: Any = _load(_Choice, {'mode': 'c'}).mode
    assert mode == 'c'


def test_an_inherited_from_spec_is_what_arguments_are_checked_against() -> None:
    """The loader calls the `from_spec` a superclass overrides, so its parameters are the ones checked."""
    assert _load(_InheritsTheFactory, 'on').mode == 'on'
    assert _load(_InheritsTheFactory, {'mode': 'on'}).mode == 'on'
    with pytest.raises(ValueError, match='invalid value for `mode`'):
        _load(_InheritsTheFactory, {'mode': 1})


def test_unresolved_hints_pass_arguments_on_as_given() -> None:
    """When the hints don't resolve, the schema lists the capability by name only, so nothing is validated."""
    assert _load(_Unresolved, {'value': 'false'}).received == 'false'


def test_a_from_spec_with_an_unreadable_signature_is_refused() -> None:
    """Only hints that don't resolve pass arguments on as given: a broken `__signature__` still raises.

    This guards against the signature read being moved inside the fallback that swallows unresolved hints.
    """

    @dataclass
    class _BadSignature(AbstractCapability[Any]):
        @classmethod
        def from_spec(cls, flag: bool) -> AbstractCapability[Any]:
            raise NotImplementedError

    _BadSignature.from_spec.__func__.__signature__ = 42

    with pytest.raises(ValueError, match='unexpected object 42'):
        Agent.from_spec({'capabilities': [{'_BadSignature': True}]}, custom_capability_types=[_BadSignature])

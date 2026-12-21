"""Tests for the shared _spec.py module."""

import functools
import sys
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Final, Literal, Protocol, Self

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel, GetCoreSchemaHandler, GetPydanticSchema, JsonValue, TypeAdapter, ValidationError
from pydantic_core import CoreSchema, SchemaError
from typing_extensions import TypeAliasType, TypedDict

from pydantic_ai import Agent
from pydantic_ai._spec import NamedSpec, build_registry, build_schema_types, load_from_registry
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    ProcessEventStream,
    SetToolMetadata,
    Thinking,
)
from pydantic_ai.tools import AgentDepsT

from .conftest import try_import

with try_import() as jsonschema_imports_successful:
    from jsonschema.validators import validator_for

with try_import() as ipython_code_mode_imports_successful:
    from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode

with try_import() as model_router_imports_successful:
    from pydantic_ai_harness.model_router import ModelRouter

if TYPE_CHECKING:
    from decimal import Decimal

    # At runtime, only the `narrow_thinking` module a test builds defines it.
    Level = Literal['low', 'high']


class TestNamedSpec:
    """Test NamedSpec parsing of all three short forms."""

    def test_bare_name(self):
        spec = NamedSpec.model_validate('MyClass')
        assert spec.name == 'MyClass'
        assert spec.arguments is None
        assert spec.args == ()
        assert spec.kwargs == {}

    def test_single_arg(self):
        spec = NamedSpec.model_validate({'MyClass': 'hello'})
        assert spec.name == 'MyClass'
        assert spec.arguments == ('hello',)
        assert spec.args == ('hello',)
        assert spec.kwargs == {}

    def test_kwargs(self):
        spec = NamedSpec.model_validate({'MyClass': {'a': 1, 'b': 2}})
        assert spec.name == 'MyClass'
        assert spec.arguments == {'a': 1, 'b': 2}
        assert spec.args == ()
        assert spec.kwargs == {'a': 1, 'b': 2}

    def test_single_non_string_arg(self):
        spec = NamedSpec.model_validate({'MyClass': 42})
        assert spec.name == 'MyClass'
        assert spec.arguments == (42,)

    def test_single_list_arg(self):
        spec = NamedSpec.model_validate({'MyClass': [1, 2, 3]})
        assert spec.name == 'MyClass'
        assert spec.arguments == ([1, 2, 3],)

    def test_long_form(self):
        spec = NamedSpec(name='MyClass', arguments={'x': 1, 'y': 2})
        assert spec.name == 'MyClass'
        assert spec.kwargs == {'x': 1, 'y': 2}

    def test_multiple_keys_error(self):
        with pytest.raises(Exception):
            NamedSpec.model_validate({'A': 1, 'B': 2})

    def test_serialize_short_form_no_args(self):
        spec = NamedSpec(name='MyClass', arguments=None)
        result = spec.model_dump(context={'use_short_form': True})
        assert result == 'MyClass'

    def test_serialize_short_form_single_arg(self):
        spec = NamedSpec(name='MyClass', arguments=('hello',))
        result = spec.model_dump(context={'use_short_form': True})
        assert result == {'MyClass': 'hello'}

    def test_serialize_short_form_kwargs(self):
        spec = NamedSpec(name='MyClass', arguments={'a': 1})
        result = spec.model_dump(context={'use_short_form': True})
        assert result == {'MyClass': {'a': 1}}


class _Base:
    @classmethod
    def get_name(cls) -> str | None:
        return cls.__name__


class Foo(_Base):
    def __init__(self, x: int = 0):
        self.x = x


class Bar(_Base):
    def __init__(self, msg: str):
        self.msg = msg


class OptedOut(_Base):
    @classmethod
    def get_name(cls) -> str | None:
        return None


class TestBuildRegistry:
    def test_basic(self):
        registry = build_registry(
            custom_types=[],
            defaults=[Foo, Bar],
            get_name=lambda c: c.get_name(),
            label='thing',
        )
        assert set(registry.keys()) == {'Foo', 'Bar'}

    def test_custom_types(self):
        registry = build_registry(
            custom_types=[Foo],
            defaults=[Bar],
            get_name=lambda c: c.get_name(),
            label='thing',
        )
        assert set(registry.keys()) == {'Foo', 'Bar'}

    def test_custom_overrides_default(self):
        class Foo2(_Base):
            @classmethod
            def get_name(cls) -> str | None:
                return 'Foo'

        registry = build_registry(
            custom_types=[Foo2],
            defaults=[Foo, Bar],
            get_name=lambda c: c.get_name(),
            label='thing',
        )
        assert registry['Foo'] is Foo2

    def test_duplicate_custom_types(self):
        with pytest.raises(ValueError, match="Duplicate thing class name: 'Foo'"):
            build_registry(
                custom_types=[Foo, Foo],
                defaults=[],
                get_name=lambda c: c.get_name(),
                label='thing',
            )

    def test_opted_out_default(self):
        registry = build_registry(
            custom_types=[],
            defaults=[Foo, OptedOut],
            get_name=lambda c: c.get_name(),
            label='thing',
        )
        assert set(registry.keys()) == {'Foo'}

    def test_opted_out_custom_raises(self):
        with pytest.raises(ValueError, match='has opted out of serialization'):
            build_registry(
                custom_types=[OptedOut],
                defaults=[],
                get_name=lambda c: c.get_name(),
                label='thing',
            )

    def test_validate_callback(self):
        def validate(cls: type[Any]) -> None:
            if cls.__name__ == 'Foo':  # pragma: no branch
                raise ValueError('Foo is not allowed')

        with pytest.raises(ValueError, match='Foo is not allowed'):
            build_registry(
                custom_types=[Foo],
                defaults=[],
                get_name=lambda c: c.get_name(),
                label='thing',
                validate=validate,
            )


class TestLoadFromRegistry:
    def test_success_no_args(self):
        registry: dict[str, type[Any]] = {'Foo': Foo}
        spec = NamedSpec(name='Foo', arguments=None)
        result = load_from_registry(registry, spec, label='thing', custom_types_param='custom_things')
        assert isinstance(result, Foo)
        assert result.x == 0

    def test_success_with_args(self):
        registry: dict[str, type[Any]] = {'Foo': Foo}
        spec = NamedSpec(name='Foo', arguments=(42,))
        result = load_from_registry(registry, spec, label='thing', custom_types_param='custom_things')
        assert isinstance(result, Foo)
        assert result.x == 42

    def test_success_with_kwargs(self):
        registry: dict[str, type[Any]] = {'Bar': Bar}
        spec = NamedSpec(name='Bar', arguments={'msg': 'hello'})
        result = load_from_registry(registry, spec, label='thing', custom_types_param='custom_things')
        assert isinstance(result, Bar)
        assert result.msg == 'hello'

    def test_not_found(self):
        registry: dict[str, type[Any]] = {'Foo': Foo}
        spec = NamedSpec(name='Baz', arguments=None)
        with pytest.raises(ValueError, match="Thing 'Baz' is not in the provided `custom_things`"):
            load_from_registry(registry, spec, label='thing', custom_types_param='custom_things')

    def test_instantiation_error(self):
        registry: dict[str, type[Any]] = {'Bar': Bar}
        spec = NamedSpec(name='Bar', arguments=None)  # Bar requires msg
        with pytest.raises(ValueError, match="Failed to instantiate thing 'Bar'"):
            load_from_registry(registry, spec, label='thing', custom_types_param='custom_things')

    def test_custom_instantiate(self):
        @dataclass
        class Baz:
            value: str

            @classmethod
            def create(cls, *args: Any, **kwargs: Any) -> 'Baz':
                return cls(value=f'custom:{args[0] if args else kwargs.get("value", "")}')

        registry: dict[str, type[Any]] = {'Baz': Baz}
        spec = NamedSpec(name='Baz', arguments=('test',))
        result = load_from_registry(
            registry,
            spec,
            label='thing',
            custom_types_param='custom_things',
            instantiate=lambda cls, args, kwargs: cls.create(*args, **kwargs),
        )
        assert result.value == 'custom:test'


@dataclass
class ObjectParam(AbstractCapability[None]):
    weights: dict[str, int] | None = None

    @classmethod
    def from_spec(cls, weights: dict[str, int] | None = None) -> Self:
        return cls(weights=weights)


class Limits(BaseModel):
    length: int


@dataclass
class ModelParam(AbstractCapability[None]):
    limits: Limits

    @classmethod
    def from_spec(cls, limits: Limits) -> Self:
        return cls(limits=Limits.model_validate(limits))


@dataclass
class WeightedParam(AbstractCapability[None]):
    weights: dict[str, int]
    label: str = 'w'


@dataclass
class AnyParam(AbstractCapability[None]):
    value: Any = None

    @classmethod
    def from_spec(cls, value: Any = None) -> Self:
        return cls(value=value)


ExternalRef = Annotated[
    dict[str, int],
    GetPydanticSchema(
        get_pydantic_json_schema=lambda core_schema, handler: {'$ref': 'https://example.com/schema.json'}
    ),
]
# A union that names itself through another alias: its JSON schema is a `$ref` cycle. Pyright rejects the
# self-reference, but Pydantic generates a schema for it.
IntOrStr = TypeAliasType('IntOrStr', 'int | StrOrInt')  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]
StrOrInt = TypeAliasType('StrOrInt', 'str | IntOrStr')


@dataclass
class ExternalRefParam(AbstractCapability[None]):
    @classmethod
    def from_spec(cls, value: ExternalRef | None = None) -> Self:
        return cls()


@dataclass
class RefCycleParam(AbstractCapability[None]):
    @classmethod
    def from_spec(cls, value: IntOrStr | None = None) -> Self:  # pyright: ignore[reportInvalidTypeForm, reportUnknownParameterType]
        return cls()


@dataclass
class CallableParam(AbstractCapability[None]):
    key: Callable[[str], str]
    limit: int = 1


@dataclass
class TypeVarGenericParam(AbstractCapability[AgentDepsT]):
    inner: AbstractCapability[AgentDepsT]
    limit: int = 1


@dataclass
class KeywordOnlyVarKeyword(AbstractCapability[None]):
    minimum: int = 0

    @classmethod
    def from_spec(cls, *, minimum: int, **kwargs: object) -> Self:
        return cls(minimum=minimum)


@dataclass
class KeywordOnlyAmongSeveralVarKeyword(AbstractCapability[None]):
    minimum: int = 0

    @classmethod
    def from_spec(cls, *, minimum: int, label: str | None = None, **unsupported: object) -> Self:
        return cls(minimum=minimum)


@dataclass
class OpenMetadata(AbstractCapability[None]):
    tools: list[str] | Literal['all'] | dict[str, JsonValue] = 'all'
    metadata: dict[str, JsonValue] = field(default_factory=dict[str, JsonValue])

    @classmethod
    def from_spec(
        cls, *, tools: list[str] | Literal['all'] | dict[str, JsonValue] = 'all', **metadata: JsonValue
    ) -> Self:
        return cls(tools=tools, metadata=metadata)


class TestBuildSchemaTypes:
    """Schema generation and spec loading make no model request, so these tests record no cassette."""

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.parametrize(
        ('arguments', 'tools', 'metadata'),
        [
            pytest.param(['a'], ['a'], {}, id='short-form-list'),
            pytest.param('all', 'all', {}, id='short-form-all'),
            pytest.param({'code_mode': True}, 'all', {'code_mode': True}, id='metadata-only'),
            pytest.param({'tools': ['a'], 'code_mode': True}, ['a'], {'code_mode': True}, id='tools-and-metadata'),
        ],
    )
    def test_variadic_keyword_capability_schema(
        self, arguments: JsonValue, tools: list[str] | Literal['all'], metadata: dict[str, JsonValue]
    ):
        """Every `SetToolMetadata` form the schema accepts loads, short forms included."""
        spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [{'SetToolMetadata': arguments}]}
        schema = AgentSpec.model_json_schema_with_capabilities()
        assert list(validator_for(schema)(schema).iter_errors(spec)) == []
        capabilities = Agent.from_spec(spec).root_capability.capabilities
        [capability] = [c for c in capabilities if isinstance(c, SetToolMetadata)]
        assert (capability.tools, capability.metadata) == (tools, metadata)

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_keyword_only_capability_schema(self):
        """Capability schemas agree with the keyword-only arguments accepted by Agent.from_spec."""

        @dataclass
        class KeywordCapability(AbstractCapability[None]):
            minimum: int = 0

            @classmethod
            def from_spec(cls, *, minimum: int) -> Self:
                return cls(minimum=minimum)

        spec = {'model': 'test', 'capabilities': [{'KeywordCapability': {'minimum': 4}}]}
        Agent.from_spec(spec, custom_capability_types=[KeywordCapability])
        schema = AgentSpec.model_json_schema_with_capabilities([KeywordCapability])
        validator = validator_for(schema)(schema)
        assert list(validator.iter_errors(spec)) == []
        scalar_spec = {'model': 'test', 'capabilities': [{'KeywordCapability': 4}]}
        assert list(validator.iter_errors(scalar_spec))
        with pytest.raises(ValueError, match='positional argument'):
            Agent.from_spec(scalar_spec, custom_capability_types=[KeywordCapability])

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.parametrize(
        ('capability', 'arguments', 'minimum'),
        [
            pytest.param(KeywordOnlyVarKeyword, {'minimum': 4}, 4, id='keyword-form'),
            pytest.param(KeywordOnlyVarKeyword, 4, None, id='short-form'),
            pytest.param(KeywordOnlyAmongSeveralVarKeyword, {'minimum': 4}, 4, id='among-several-keyword-form'),
            pytest.param(KeywordOnlyAmongSeveralVarKeyword, 4, None, id='among-several-short-form'),
        ],
    )
    def test_keyword_only_var_keyword_capability_schema(
        self,
        capability: type[KeywordOnlyVarKeyword] | type[KeywordOnlyAmongSeveralVarKeyword],
        arguments: JsonValue,
        minimum: int | None,
    ):
        """A keyword-only parameter of a target taking `**kwargs` takes its value in the keyword form only.

        The loader passes a short form's value positionally, which such a parameter rejects.
        """
        name = capability.__name__
        spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [{name: arguments}]}
        schema = AgentSpec.model_json_schema_with_capabilities([capability])
        assert (list(validator_for(schema)(schema).iter_errors(spec)) == []) is (minimum is not None)
        if minimum is None:
            with pytest.raises(ValueError, match='positional argument'):
                Agent.from_spec(spec, custom_capability_types=[capability])
        else:
            capabilities = Agent.from_spec(spec, custom_capability_types=[capability]).root_capability.capabilities
            assert [c.minimum for c in capabilities if isinstance(c, capability)] == [minimum]

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.parametrize(
        ('arguments', 'tools', 'metadata'),
        [
            pytest.param({'code_mode': True}, 'all', {'code_mode': True}, id='metadata-only'),
            pytest.param({'tools': ['a'], 'code_mode': True}, ['a'], {'code_mode': True}, id='tools-and-metadata'),
        ],
    )
    def test_open_metadata_capability_schema(
        self, arguments: JsonValue, tools: list[str] | Literal['all'], metadata: dict[str, JsonValue]
    ):
        """A target taking `**kwargs` keeps its short form for a keyword-only parameter whose type accepts an object.

        The loader reads that short form's object as keyword arguments, which the target takes.
        """
        spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [{'OpenMetadata': arguments}]}
        schema = AgentSpec.model_json_schema_with_capabilities([OpenMetadata])
        assert [key for key in schema['$defs'] if key.endswith('_OpenMetadata')] == ['short_spec_OpenMetadata']
        assert list(validator_for(schema)(schema).iter_errors(spec)) == []
        capabilities = Agent.from_spec(spec, custom_capability_types=[OpenMetadata]).root_capability.capabilities
        [capability] = [c for c in capabilities if isinstance(c, OpenMetadata)]
        assert (capability.tools, capability.metadata) == (tools, metadata)

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.parametrize(
        ('arguments', 'weights'),
        [
            pytest.param({'weights': {'a': 1}}, {'a': 1}, id='keyword-form'),
            pytest.param(None, None, id='short-form'),
        ],
    )
    def test_object_param_capability_schema(self, arguments: JsonValue, weights: dict[str, int] | None):
        """Every form the schema accepts for a sole object-typed parameter loads as that parameter's value."""
        spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [{'ObjectParam': arguments}]}
        schema = AgentSpec.model_json_schema_with_capabilities([ObjectParam])
        assert list(validator_for(schema)(schema).iter_errors(spec)) == []
        capabilities = Agent.from_spec(spec, custom_capability_types=[ObjectParam]).root_capability.capabilities
        [capability] = [c for c in capabilities if isinstance(c, ObjectParam)]
        assert capability.weights == weights

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_object_param_capability_schema_rejects_object_short_form(self):
        """The short form rejects an object, since the loader reads one as keyword arguments."""
        schema = AgentSpec.model_json_schema_with_capabilities([ObjectParam])
        validator = validator_for(schema)(schema)

        unknown_keyword = {'model': 'test', 'capabilities': [{'ObjectParam': {'a': 1}}]}
        assert list(validator.iter_errors(unknown_keyword))
        with pytest.raises(ValueError, match="unexpected keyword argument 'a'"):
            Agent.from_spec(unknown_keyword, custom_capability_types=[ObjectParam])

        # `{'weights': 5}` is a valid `dict[str, int]`, but the loader would pass it as `weights=5`.
        mistyped = {'model': 'test', 'capabilities': [{'ObjectParam': {'weights': 5}}]}
        assert list(validator.iter_errors(mistyped))

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_model_param_capability_schema(self):
        """A sole model-typed parameter, whose schema is a `$ref`, takes its value in the keyword form only."""
        schema = AgentSpec.model_json_schema_with_capabilities([ModelParam])
        validator = validator_for(schema)(schema)
        keyword_form = {'model': 'test', 'capabilities': [{'ModelParam': {'limits': {'length': 4}}}]}
        assert list(validator.iter_errors(keyword_form)) == []
        capabilities = Agent.from_spec(keyword_form, custom_capability_types=[ModelParam]).root_capability.capabilities
        assert [c.limits for c in capabilities if isinstance(c, ModelParam)] == [Limits(length=4)]
        short_form = {'model': 'test', 'capabilities': [{'ModelParam': {'length': 4}}]}
        assert list(validator.iter_errors(short_form))

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.parametrize(
        ('arguments', 'valid', 'value'),
        [
            pytest.param(5, True, 5, id='short-form-scalar'),
            pytest.param({'value': {'a': 1}}, True, {'a': 1}, id='keyword-form-object'),
            pytest.param({'a': 1}, False, None, id='short-form-object'),
        ],
    )
    def test_any_param_capability_schema(self, arguments: JsonValue, valid: bool, value: JsonValue):
        """A sole `Any`-typed parameter, whose schema has no `type`, takes a string-keyed object in the keyword form only."""
        spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [{'AnyParam': arguments}]}
        schema = AgentSpec.model_json_schema_with_capabilities([AnyParam])
        assert (list(validator_for(schema)(schema).iter_errors(spec)) == []) is valid
        if valid:
            capabilities = Agent.from_spec(spec, custom_capability_types=[AnyParam]).root_capability.capabilities
            assert [c.value for c in capabilities if isinstance(c, AnyParam)] == [value]

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.parametrize(
        ('arguments', 'valid'),
        [
            pytest.param({'weights': {'a': 1}}, True, id='keyword-form'),
            pytest.param({'a': 1}, False, id='short-form-object'),
            pytest.param({}, False, id='short-form-empty'),
        ],
    )
    def test_multi_param_object_capability_schema(self, arguments: JsonValue, valid: bool):
        """A sole required object-typed parameter among several takes a string-keyed object in the keyword form only."""
        spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [{'WeightedParam': arguments}]}
        schema = AgentSpec.model_json_schema_with_capabilities([WeightedParam])
        assert (list(validator_for(schema)(schema).iter_errors(spec)) == []) is valid
        if valid:
            capabilities = Agent.from_spec(spec, custom_capability_types=[WeightedParam]).root_capability.capabilities
            assert [c.weights for c in capabilities if isinstance(c, WeightedParam)] == [{'a': 1}]
        else:
            with pytest.raises(ValueError, match="Failed to instantiate capability 'WeightedParam'"):
                Agent.from_spec(spec, custom_capability_types=[WeightedParam])

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_empty_capability_entry_schema(self):
        """The schema rejects an empty capability entry, which names no capability."""
        spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [{}]}
        schema = AgentSpec.model_json_schema_with_capabilities()
        assert list(validator_for(schema)(schema).iter_errors(spec))
        with pytest.raises(ValidationError, match='Field required'):
            Agent.from_spec(spec)

    def test_schema_error_param_capability_schema(self):
        """A short-form parameter type with no core schema raises from the full schema, which names the field."""

        class Session(Protocol):
            id: str

        @dataclass
        class SessionParam(AbstractCapability[None]):
            session: Session
            label: str = 'x'

        with pytest.raises(SchemaError, match='Field "capabilities"'):
            AgentSpec.model_json_schema_with_capabilities([SessionParam])

    @pytest.mark.parametrize('capability', [ExternalRefParam, RefCycleParam])
    def test_unresolved_ref_param_capability_schema(self, capability: type[AbstractCapability[None]]):
        """A sole parameter whose schema has a `$ref` outside `$defs`, or a `$ref` cycle, keeps its short form."""
        name = capability.get_serialization_name()
        schema = AgentSpec.model_json_schema_with_capabilities([capability])
        assert [key for key in schema['$defs'] if key.endswith(f'_{name}')] == [f'short_spec_{name}']
        spec = {'model': 'test', 'capabilities': [name]}
        capabilities = Agent.from_spec(spec, custom_capability_types=[capability]).root_capability.capabilities
        assert [type(c) for c in capabilities if isinstance(c, capability)] == [capability]

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_unrepresentable_param_capability_schema(self):
        """A sole parameter with no JSON schema drops the capability's short form instead of raising."""

        class Client: ...

        @dataclass
        class ClientParam(AbstractCapability[None]):
            @classmethod
            def from_spec(cls, client: Client | None = None) -> Self:
                return cls()

        schema = AgentSpec.model_json_schema_with_capabilities([ClientParam])
        assert [key for key in schema['$defs'] if key.endswith('_ClientParam')] == []
        name_only = {'model': 'test', 'capabilities': ['ClientParam']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) == []
        capabilities = Agent.from_spec(name_only, custom_capability_types=[ClientParam]).root_capability.capabilities
        assert [c for c in capabilities if isinstance(c, ClientParam)] == [ClientParam()]

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.parametrize('capability', [CallableParam, TypeVarGenericParam])
    def test_required_unrepresentable_param_capability_schema(self, capability: type[AbstractCapability[None]]):
        """A required parameter with no JSON form leaves the capability out of the schema, since no spec entry can load it.

        Not a VCR test: schema generation and `Agent.from_spec` run before any model request.
        """
        name = capability.__name__
        schema = AgentSpec.model_json_schema_with_capabilities([capability])
        assert [key for key in schema['$defs'] if key.endswith(f'_{name}')] == []
        validator = validator_for(schema)(schema)
        entries: list[JsonValue] = [name, {name: {'limit': 2}}]
        for entry in entries:
            spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [entry]}
            assert list(validator.iter_errors(spec))
            with pytest.raises(ValueError, match='missing 1 required positional argument'):
                Agent.from_spec(spec, custom_capability_types=[capability])

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_unannotated_required_param_capability_schema(self):
        """An unannotated required parameter accepts any value, so the schema rejects the name alone.

        Not a VCR test: schema generation and `Agent.from_spec` run before any model request.
        """

        @dataclass
        class UnannotatedParam(AbstractCapability[None]):
            threshold: int

            @classmethod
            def from_spec(cls, threshold) -> Self:  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
                return cls(threshold=threshold)  # pyright: ignore[reportUnknownArgumentType]

        schema = AgentSpec.model_json_schema_with_capabilities([UnannotatedParam])
        validator = validator_for(schema)(schema)
        name_only = {'model': 'test', 'capabilities': ['UnannotatedParam']}
        assert list(validator.iter_errors(name_only))
        with pytest.raises(ValueError, match="missing 1 required positional argument: 'threshold'"):
            Agent.from_spec(name_only, custom_capability_types=[UnannotatedParam])
        entries: list[JsonValue] = [{'UnannotatedParam': 3}, {'UnannotatedParam': {'threshold': 3}}]
        for entry in entries:
            spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [entry]}
            assert list(validator.iter_errors(spec)) == []
            capabilities = Agent.from_spec(
                spec, custom_capability_types=[UnannotatedParam]
            ).root_capability.capabilities
            assert [c.threshold for c in capabilities if isinstance(c, UnannotatedParam)] == [3]

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_unannotated_optional_param_capability_schema(self):
        """An unannotated optional parameter leaves the schema of a sole object-typed parameter rejecting objects.

        Not a VCR test: schema generation and `Agent.from_spec` run before any model request.
        """

        @dataclass
        class WeightsWithFlag(AbstractCapability[None]):
            weights: dict[str, int]

            @classmethod
            def from_spec(cls, weights: dict[str, int], flag=False) -> Self:  # pyright: ignore[reportMissingParameterType]
                return cls(weights=weights)

        schema = AgentSpec.model_json_schema_with_capabilities([WeightsWithFlag])
        short_form_object = {'model': 'test', 'capabilities': [{'WeightsWithFlag': {'a': 1}}]}
        assert list(validator_for(schema)(schema).iter_errors(short_form_object))
        with pytest.raises(ValueError, match="unexpected keyword argument 'a'"):
            Agent.from_spec(short_form_object, custom_capability_types=[WeightsWithFlag])

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_type_checking_only_optional_hint_capability_schema(self):
        """An optional parameter whose hint resolves only under `TYPE_CHECKING` is left out; the others stay.

        Not a VCR test: schema generation and `Agent.from_spec` run before any model request.
        """

        @dataclass
        class PricedLabel(AbstractCapability[None]):
            label: str
            limit: int = 3
            rate: 'Decimal | None' = None

        schema = AgentSpec.model_json_schema_with_capabilities([PricedLabel])
        assert schema['$defs']['spec_params_PricedLabel'] == snapshot(
            {
                'additionalProperties': False,
                'properties': {
                    'label': {'title': 'Label', 'type': 'string'},
                    'limit': {'title': 'Limit', 'type': 'integer'},
                    'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                    'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                    'defer_loading': {
                        'anyOf': [{'type': 'boolean'}, {'const': 'require_approval', 'type': 'string'}],
                        'title': 'Defer Loading',
                    },
                },
                'required': ['label'],
                'title': 'spec_params_PricedLabel',
                'type': 'object',
            }
        )
        validator = validator_for(schema)(schema)
        entries: list[JsonValue] = [{'PricedLabel': 'x'}, {'PricedLabel': {'label': 'x', 'limit': 2}}]
        for entry in entries:
            spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [entry]}
            assert list(validator.iter_errors(spec)) == []
            capabilities = Agent.from_spec(spec, custom_capability_types=[PricedLabel]).root_capability.capabilities
            assert [c.label for c in capabilities if isinstance(c, PricedLabel)] == ['x']

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_type_checking_only_required_hint_capability_schema(self):
        """A required parameter whose hint resolves only under `TYPE_CHECKING` accepts any value.

        The name-only entry stays valid, as when none of its hints resolved. Not a VCR test: schema generation and `Agent.from_spec` run before any model request.
        """

        @dataclass
        class Priced(AbstractCapability[None]):
            rate: 'Decimal'
            limit: int = 3

        schema = AgentSpec.model_json_schema_with_capabilities([Priced])
        assert schema['$defs']['spec_params_Priced'] == snapshot(
            {
                'additionalProperties': False,
                'properties': {
                    'limit': {'title': 'Limit', 'type': 'integer'},
                    'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                    'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                    'defer_loading': {
                        'anyOf': [{'type': 'boolean'}, {'const': 'require_approval', 'type': 'string'}],
                        'title': 'Defer Loading',
                    },
                    'rate': {'title': 'Rate'},
                },
                'required': ['rate'],
                'title': 'spec_params_Priced',
                'type': 'object',
            }
        )
        validator = validator_for(schema)(schema)
        name_only = {'model': 'test', 'capabilities': ['Priced']}
        assert list(validator.iter_errors(name_only)) == []
        entries: list[JsonValue] = [{'Priced': 1.5}, {'Priced': {'rate': 1.5, 'limit': 2}}]
        for entry in entries:
            spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [entry]}
            assert list(validator.iter_errors(spec)) == []
            capabilities = Agent.from_spec(spec, custom_capability_types=[Priced]).root_capability.capabilities
            assert [c.rate for c in capabilities if isinstance(c, Priced)] == [1.5]

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_type_checking_only_hint_schema_error_capability_schema(self):
        """A class whose schema can't be built from the hints that resolve publishes its name alone.

        Not a VCR test: schema generation and `Agent.from_spec` run before any model request.
        """

        class Session(Protocol):
            id: str

        @dataclass
        class PricedSession(AbstractCapability[None]):
            session: Session | None = None
            rate: 'Decimal | None' = None

        schema = AgentSpec.model_json_schema_with_capabilities([PricedSession])
        assert [key for key in schema['$defs'] if key.endswith('_PricedSession')] == []
        name_only = {'model': 'test', 'capabilities': ['PricedSession']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) == []
        capabilities = Agent.from_spec(name_only, custom_capability_types=[PricedSession]).root_capability.capabilities
        assert [c for c in capabilities if isinstance(c, PricedSession)] == [PricedSession()]

    def test_type_checking_only_hint_from_spec_schema(self):
        """A `from_spec` override's hints are resolved together, so one that resolves only under `TYPE_CHECKING` raises.

        It may take parameters its signature doesn't show. Not a VCR test: schema generation runs before any model
        request.
        """

        @dataclass
        class PricedFromSpec(AbstractCapability[None]):
            limit: int = 3

            @classmethod
            def from_spec(cls, limit: int = 3, rate: 'Decimal | None' = None) -> Self:
                return cls(limit=limit)  # pragma: no cover

        with pytest.raises(NameError, match="name 'Decimal' is not defined"):
            AgentSpec.model_json_schema_with_capabilities([PricedFromSpec])

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_type_checking_only_hint_unloadable_capability_schema(self):
        """A class left with no spec form keeps its name-only entry, as when none of its hints resolved.

        Not a VCR test: schema generation runs before any model request.
        """

        @dataclass
        class PricedHook(AbstractCapability[None]):
            hook: Callable[[], None]
            rate: 'Decimal | None' = None

        schema = AgentSpec.model_json_schema_with_capabilities([PricedHook])
        name_only = {'model': 'test', 'capabilities': ['PricedHook']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) == []

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.skipif(sys.version_info < (3, 14), reason='an unquoted `TYPE_CHECKING`-only hint needs PEP 649')
    def test_lazy_type_checking_only_hint_capability_schema(self):
        """An unquoted `TYPE_CHECKING`-only hint, evaluated lazily on 3.14+, keeps the name-only entry.

        Not a VCR test: schema generation runs before any model request.
        """

        @dataclass
        class LazyPriced(AbstractCapability[None]):
            label: str = 'x'
            rate: Decimal | None = None

        schema = AgentSpec.model_json_schema_with_capabilities([LazyPriced])
        assert [key for key in schema['$defs'] if key.endswith('_LazyPriced')] == []
        name_only = {'model': 'test', 'capabilities': ['LazyPriced']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) == []

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_type_checking_only_hint_unregistered_base_module_capability_schema(self):
        """A subclass of a capability whose module isn't in `sys.modules` keeps the parameters whose hints resolve.

        Not a VCR test: schema generation runs before any model request.
        """

        @dataclass
        class Plugin(AbstractCapability[None]):
            root: str = 'x'

        # Like a plugin module loaded from a file without registering it in `sys.modules`.
        Plugin.__module__ = 'unregistered_plugin'

        @dataclass
        class PricedPlugin(Plugin):
            rate: 'Decimal | None' = None

        schema = AgentSpec.model_json_schema_with_capabilities([PricedPlugin])
        spec = {'model': 'test', 'capabilities': [{'PricedPlugin': {'root': 'y'}}]}
        assert list(validator_for(schema)(schema).iter_errors(spec)) == []

    def test_type_checking_only_hint_inherited_static_from_spec_schema(self):
        """A class whose `__init__` hints don't all resolve keeps the schema of a `staticmethod` `from_spec` it inherits.

        Not a VCR test: schema generation runs before any model request.
        """

        @dataclass
        class StaticBase(AbstractCapability[None]):
            label: str = 'x'

            @staticmethod
            def from_spec(*args: Any, **kwargs: Any) -> AbstractCapability[Any]:
                return StaticBase(*args, **kwargs)  # pragma: no cover

        @dataclass
        class PricedStatic(StaticBase):
            rate: 'Decimal | None' = None

        schema = AgentSpec.model_json_schema_with_capabilities([PricedStatic])
        assert {key: schema['$defs'][key] for key in schema['$defs'] if key.endswith('_PricedStatic')} == snapshot({})

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.parametrize(
        'annotation',
        [
            pytest.param('list[', id='syntax-error'),
            pytest.param('int(1) / 0', id='zero-division'),
            pytest.param(Literal, id='bare-literal'),
        ],
    )
    def test_malformed_hint_next_to_type_checking_only_hint_capability_schema(self, annotation: object):
        """A malformed hint next to one that doesn't resolve keeps the name-only entry.

        Not a VCR test: schema generation runs before any model request.
        """

        @dataclass
        class Malformed(AbstractCapability[None]):
            rate: 'Decimal | None' = None
            odd: annotation = None  # pyright: ignore[reportInvalidTypeForm]

        schema = AgentSpec.model_json_schema_with_capabilities([Malformed])
        assert [key for key in schema['$defs'] if key.endswith('_Malformed')] == []
        name_only = {'model': 'test', 'capabilities': ['Malformed']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) == []

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.parametrize(
        'annotation',
        [pytest.param(5, id='int'), pytest.param(..., id='ellipsis'), pytest.param((int, str), id='tuple')],
    )
    def test_non_type_hint_next_to_type_checking_only_hint_capability_schema(self, annotation: object):
        """A hint that isn't a type, next to one that doesn't resolve, is left out like it, without a warning from pydantic.

        Not a VCR test: schema generation runs before any model request.
        """

        @dataclass
        class Valued(AbstractCapability[None]):
            label: str = 'x'
            rate: 'Decimal | None' = None
            odd: annotation = None  # pyright: ignore[reportInvalidTypeForm]

        schema = AgentSpec.model_json_schema_with_capabilities([Valued])
        assert list(schema['$defs']['spec_params_Valued']['properties']) == [
            'label',
            'id',
            'description',
            'defer_loading',
        ]
        spec = {'model': 'test', 'capabilities': [{'Valued': {'label': 'y'}}]}
        assert list(validator_for(schema)(schema).iter_errors(spec)) == []

    def test_type_checking_only_hint_schema_leaves_other_threads_warnings(self):
        """Building a capability's per-parameter schema doesn't change the warning filters another thread warns under.

        The other thread runs while the schema builds and is joined before the build goes on, so nothing races or waits.

        Not a VCR test: schema generation runs before any model request.
        """

        class UnrelatedWarning(Warning):
            pass

        raised: list[Warning] = []

        def warn_in_other_thread() -> None:
            try:
                warnings.warn('unrelated', UnrelatedWarning, stacklevel=1)
            except UnrelatedWarning as e:  # pragma: no cover
                raised.append(e)

        def build_with_other_thread(source: object, handler: GetCoreSchemaHandler) -> CoreSchema:
            thread = threading.Thread(target=warn_in_other_thread)
            thread.start()
            thread.join()
            return handler(source)

        @dataclass
        class Threaded(AbstractCapability[None]):
            count: Annotated[int, GetPydanticSchema(build_with_other_thread)] = 0
            rate: 'Decimal | None' = None

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UnrelatedWarning)
            AgentSpec.model_json_schema_with_capabilities([Threaded])
        assert raised == []

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_inherited_field_hints_resolve_in_declaring_module_capability_schema(self):
        """A `@dataclass` subclass of a shipped capability, in another module, keeps the fields it inherits.

        Each field's hint resolves in the module of the class that declares it, as `typing.get_type_hints` does, and
        building the schema emits no warning. Not a VCR test: schema generation and `Agent.from_spec` run before any
        model request.
        """

        @dataclass
        class LabeledThinking(Thinking):
            label: str = 'x'

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            schema = AgentSpec.model_json_schema_with_capabilities([LabeledThinking])
        assert schema['$defs']['spec_params_LabeledThinking'] == snapshot(
            {
                'additionalProperties': False,
                'properties': {
                    'effort': {
                        'anyOf': [
                            {'type': 'boolean'},
                            {'enum': ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'], 'type': 'string'},
                        ],
                        'title': 'Effort',
                    },
                    'label': {'title': 'Label', 'type': 'string'},
                    'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                    'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                    'defer_loading': {
                        'anyOf': [{'type': 'boolean'}, {'const': 'require_approval', 'type': 'string'}],
                        'title': 'Defer Loading',
                    },
                    'summary': {'anyOf': [{'type': 'boolean'}, {'type': 'null'}], 'title': 'Summary'},
                },
                'title': 'spec_params_LabeledThinking',
                'type': 'object',
            }
        )
        validator = validator_for(schema)(schema)
        entries: list[JsonValue] = ['LabeledThinking', {'LabeledThinking': {'effort': 'high', 'label': 'y'}}]
        loaded: list[tuple[object, str]] = []
        for entry in entries:
            spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [entry]}
            assert list(validator.iter_errors(spec)) == []
            capabilities = Agent.from_spec(spec, custom_capability_types=[LabeledThinking]).root_capability.capabilities
            loaded.extend((c.effort, c.label) for c in capabilities if isinstance(c, LabeledThinking))
        assert loaded == [(True, 'x'), ('high', 'y')]
        invalid_effort = {'model': 'test', 'capabilities': [{'LabeledThinking': {'effort': 'extreme'}}]}
        assert list(validator.iter_errors(invalid_effort)) != []

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_inherited_field_hints_without_json_form_capability_schema(self):
        """A subclass inheriting a required field with no JSON form publishes no entry, since no spec entry can load it.

        Its inherited hints resolve in the modules declaring them, so it's described like a class declaring the fields
        itself. Building the schema emits no warning. Not a VCR test: schema generation and `Agent.from_spec` run
        before any model request.
        """

        @dataclass
        class GroupedCapabilities(CombinedCapability[None]):
            pass

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            schema = AgentSpec.model_json_schema_with_capabilities([GroupedCapabilities])
        assert [key for key in schema['$defs'] if key.endswith('_GroupedCapabilities')] == []
        name_only = {'model': 'test', 'capabilities': ['GroupedCapabilities']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) != []
        with pytest.raises(ValueError, match="missing 1 required positional argument: 'capabilities'"):
            Agent.from_spec(name_only, custom_capability_types=[GroupedCapabilities])

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.skipif(
        not ipython_code_mode_imports_successful(), reason='pydantic-ai-harness with the ipython extra not installed'
    )
    def test_inherited_field_hints_two_level_subclass_capability_schema(self):
        """A `@dataclass` subclass of a user subclass of `IPythonCodeMode` keeps the name-only entry, with no warning.

        Its spec forms can't be built from the fields it inherits. Not a VCR test: schema generation and
        `Agent.from_spec` run before any model request.
        """

        @dataclass
        class MyCodeMode(IPythonCodeMode[None]):
            label: str = 'x'

        @dataclass
        class MyCodeModeV2(MyCodeMode):
            pass

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            schema = AgentSpec.model_json_schema_with_capabilities([MyCodeModeV2])
        name_only = {'model': 'test', 'capabilities': ['MyCodeModeV2']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) == []
        capabilities = Agent.from_spec(name_only, custom_capability_types=[MyCodeModeV2]).root_capability.capabilities
        assert [type(c) for c in capabilities if isinstance(c, MyCodeModeV2)] == [MyCodeModeV2]

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_inherited_field_hints_diamond_subclass_capability_schema(self):
        """A `@dataclass` subclass of two subclasses of `Thinking`, one narrowing `effort`, builds with no warning.

        Before 3.14, `@dataclass` gives the generated `__init__` the `effort` annotation of `Thinking`, not of the base
        that narrows it. Not a VCR test: schema generation and `Agent.from_spec` run before any model request.
        """

        @dataclass
        class HighThinking(Thinking):
            effort: Literal['low', 'high'] = 'high'  # pyright: ignore[reportIncompatibleVariableOverride]

        @dataclass
        class TaggedThinking(Thinking):
            tag: str = 't'

        @dataclass
        class BothThinking(TaggedThinking, HighThinking):
            pass

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            schema = AgentSpec.model_json_schema_with_capabilities([BothThinking])
        validator = validator_for(schema)(schema)
        entries: list[JsonValue] = ['BothThinking', {'BothThinking': {'tag': 'y'}}]
        loaded: list[str] = []
        for entry in entries:
            spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [entry]}
            assert list(validator.iter_errors(spec)) == []
            capabilities = Agent.from_spec(spec, custom_capability_types=[BothThinking]).root_capability.capabilities
            loaded.extend(c.tag for c in capabilities if isinstance(c, BothThinking))
        assert loaded == ['t', 'y']

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_inherited_field_hints_narrowing_intermediate_capability_schema(self, monkeypatch: pytest.MonkeyPatch):
        """A `@dataclass` subclass of a plain class narrowing `Thinking.effort` in its module builds with no warning.

        From 3.14, the generated `__init__` takes the narrowing annotation, which names a type of that module. Not a VCR
        test: schema generation and `Agent.from_spec` run before any model request.
        """
        narrow_module = ModuleType('narrow_thinking')
        narrow_module.__dict__['Level'] = Literal['low', 'high']
        monkeypatch.setitem(sys.modules, 'narrow_thinking', narrow_module)

        class NarrowThinking(Thinking):
            """Not a dataclass: narrows `effort` for type checkers only."""

            effort: 'Level'  # pyright: ignore[reportIncompatibleVariableOverride]

        NarrowThinking.__module__ = 'narrow_thinking'

        @dataclass
        class MyThinking(NarrowThinking):
            pass

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            schema = AgentSpec.model_json_schema_with_capabilities([MyThinking])
        name_only = {'model': 'test', 'capabilities': ['MyThinking']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) == []
        capabilities = Agent.from_spec(name_only, custom_capability_types=[MyThinking]).root_capability.capabilities
        assert [type(c) for c in capabilities if isinstance(c, MyThinking)] == [MyThinking]

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_inherited_field_hints_decorated_init_with_required_callable_publishes_no_form(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A decorated `__init__` taking a required callable publishes no entry, as when every hint resolves as written.

        `Thinking.defer_loading` names `DeferLoading`, which this class's module doesn't import. Not a VCR test: schema
        generation runs before any model request.
        """
        bare_module = ModuleType('bare_callable_thinking')
        bare_module.__dict__['Callable'] = Callable
        monkeypatch.setitem(sys.modules, 'bare_callable_thinking', bare_module)

        class KeyedThinking(Thinking):
            pass

        KeyedThinking.__module__ = 'bare_callable_thinking'
        KeyedThinking.__annotations__ = {'key': 'Callable[[str], str]'}
        keyed = dataclass(kw_only=True)(KeyedThinking)
        generated_init: Callable[..., None] = keyed.__init__

        @functools.wraps(generated_init)
        def decorated_init(self: object, *args: object, **kwargs: object) -> None:
            generated_init(self, *args, **kwargs)

        keyed.__init__ = decorated_init

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            schema = AgentSpec.model_json_schema_with_capabilities([keyed])
        assert [key for key in schema['$defs'] if key.endswith('_KeyedThinking')] == []
        name_only = {'model': 'test', 'capabilities': ['KeyedThinking']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) != []

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_inherited_field_hints_module_without_imports_capability_schema(self, monkeypatch: pytest.MonkeyPatch):
        """Subclasses in a module that imports nothing are described as if they declared the fields they inherit.

        `AbstractCapability.defer_loading`'s hint names `DeferLoading`, which resolves in the module declaring it. So
        one subclass publishes forms that load with `defer_loading='require_approval'`, and one with a required
        callable publishes no entry, not a name-only entry that can't load. Not a VCR test: schema generation and
        `Agent.from_spec` run before any model request.
        """
        bare_module = ModuleType('bare_capabilities')
        monkeypatch.setitem(sys.modules, 'bare_capabilities', bare_module)

        class Labeled(AbstractCapability[None]):
            label: 'str' = 'x'

        class Keyed(AbstractCapability[None]):
            key: 'Callable[[str], str]'

        Labeled.__module__ = Keyed.__module__ = 'bare_capabilities'
        bare_module.__dict__['Callable'] = Callable
        labeled = dataclass(Labeled)
        keyed = dataclass(Keyed)

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            schema = AgentSpec.model_json_schema_with_capabilities([labeled, keyed])
        assert schema['$defs']['spec_params_Labeled']['properties']['defer_loading'] == snapshot(
            {'anyOf': [{'type': 'boolean'}, {'const': 'require_approval', 'type': 'string'}], 'title': 'Defer Loading'}
        )
        assert [key for key in schema['$defs'] if key.endswith('_Keyed')] == []
        validator = validator_for(schema)(schema)
        entry: JsonValue = {'Labeled': {'id': 'labeled', 'defer_loading': 'require_approval', 'label': 'y'}}
        spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [entry]}
        assert list(validator.iter_errors(spec)) == []
        capabilities = Agent.from_spec(spec, custom_capability_types=[labeled]).root_capability.capabilities
        assert [(c.defer_loading, c.label) for c in capabilities if isinstance(c, labeled)] == [
            ('require_approval', 'y')
        ]
        assert list(validator.iter_errors({'model': 'test', 'capabilities': ['Keyed']})) != []

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_inherited_field_hints_final_field_capability_schema(self):
        """A subclass of `Thinking` with `Final` fields takes the fields' types for them, with no warning.

        `@dataclass` copies the `Final[int]` annotation to the `__init__` parameter, which takes an `int`, and a bare
        `Final` names no type, so its parameter takes any value. Not a VCR test: schema generation and
        `Agent.from_spec` run before any model request.
        """

        @dataclass
        class FinalThinking(Thinking):
            budget: Final[int] = 1
            label: Final = 'x'

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            schema = AgentSpec.model_json_schema_with_capabilities([FinalThinking])
        properties = schema['$defs']['spec_params_FinalThinking']['properties']
        assert (properties['budget'], properties['label']) == snapshot(
            ({'title': 'Budget', 'type': 'integer'}, {'title': 'Label'})
        )
        validator = validator_for(schema)(schema)
        entries: list[JsonValue] = ['FinalThinking', {'FinalThinking': {'budget': 2}}]
        loaded: list[int] = []
        for entry in entries:
            spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [entry]}
            assert list(validator.iter_errors(spec)) == []
            capabilities = Agent.from_spec(spec, custom_capability_types=[FinalThinking]).root_capability.capabilities
            loaded.extend(c.budget for c in capabilities if isinstance(c, FinalThinking))
        assert loaded == [1, 2]
        assert list(validator.iter_errors({'model': 'test', 'capabilities': [{'FinalThinking': {'budget': 'x'}}]}))

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    @pytest.mark.skipif(not model_router_imports_successful(), reason='pydantic-ai-harness not installed')
    def test_inherited_field_hints_opted_in_subclass_capability_schema(self):
        """Subclasses opting `ProcessEventStream` and `ModelRouter` into specs accept their names, with no warning.

        Not a VCR test: schema generation runs before any model request.
        """

        @dataclass
        class MyStream(ProcessEventStream[None]):
            @classmethod
            def get_serialization_name(cls) -> str | None:
                return 'MyStream'

        @dataclass
        class MyRouter(ModelRouter[None]):
            @classmethod
            def get_serialization_name(cls) -> str | None:
                return 'MyRouter'

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            schema = AgentSpec.model_json_schema_with_capabilities([MyStream, MyRouter])
        name_only: dict[str, JsonValue] = {'model': 'test', 'capabilities': ['MyStream', 'MyRouter']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) == []

    def test_type_checking_only_hint_subclass_of_shipped_capability_schema(self):
        """A subclass's own field whose hint resolves only under `TYPE_CHECKING` is left out; its inherited fields stay.

        Not a VCR test: schema generation runs before any model request.
        """

        @dataclass
        class PricedThinking(Thinking):
            rate: 'Decimal | None' = None

        schema = AgentSpec.model_json_schema_with_capabilities([PricedThinking])
        assert list(schema['$defs']['spec_params_PricedThinking']['properties']) == snapshot(
            ['effort', 'id', 'description', 'defer_loading', 'summary']
        )

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_type_checking_only_hint_self_and_cls_fields_capability_schema(self):
        """A field named `self` is a spec parameter like any other, and a field named `cls` is left out.

        `@dataclass` names the receiver of the `__init__` it generates `__dataclass_self__` when a field is named
        `self`, and the receiver is never a spec parameter. Not a VCR test: schema generation and `Agent.from_spec` run
        before any model request.
        """

        @dataclass
        class SelfField(AbstractCapability[None]):
            self: int
            rate: 'Decimal | None' = None

        @dataclass
        class ClsField(AbstractCapability[None]):
            cls: int = 0
            rate: 'Decimal | None' = None

        schema = AgentSpec.model_json_schema_with_capabilities([SelfField, ClsField])
        assert {
            name: list(schema['$defs'][f'spec_params_{name}']['properties']) for name in ('SelfField', 'ClsField')
        } == (
            snapshot(
                {
                    'SelfField': ['self', 'id', 'description', 'defer_loading'],
                    'ClsField': ['id', 'description', 'defer_loading'],
                }
            )
        )
        validator = validator_for(schema)(schema)
        assert list(validator.iter_errors({'model': 'test', 'capabilities': [{'SelfField': {}}]})) != []
        entries: list[JsonValue] = [{'SelfField': 5}, {'SelfField': {'self': 5}}]
        for entry in entries:
            spec: dict[str, JsonValue] = {'model': 'test', 'capabilities': [entry]}
            assert list(validator.iter_errors(spec)) == []
            capabilities = Agent.from_spec(spec, custom_capability_types=[SelfField]).root_capability.capabilities
            assert [c.self for c in capabilities if isinstance(c, SelfField)] == [5]
        # The default `from_spec(cls, *args, **kwargs)` takes `cls` itself, so a keyword `cls` collides with it.
        assert list(validator.iter_errors({'model': 'test', 'capabilities': [{'ClsField': {'cls': 5}}]})) != []

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_type_checking_only_hint_hand_written_init_capability_schema(self):
        """An `__init__` that `@dataclass` didn't generate keeps the name-only entry.

        It may take parameters its signature doesn't show, or under other names: `Regional` gets a default for `region`
        from its decorator, and `ThisRet` takes the instance as `this`. Not a VCR test: schema generation and
        `Agent.from_spec` run before any model request.
        """

        @dataclass(init=False)
        class ThisRet(AbstractCapability[None]):
            n: int = 0

            def __init__(this, n: int = 0) -> 'Decimal':  # pyright: ignore[reportSelfClsParameterName,reportGeneralTypeIssues,reportReturnType]
                this.n = n

        def region_default(init: Callable[..., None]) -> Callable[..., None]:
            @functools.wraps(init)
            def wrapper(self: object, *args: object, **kwargs: object) -> None:
                if not args:
                    kwargs.setdefault('region', 'eu')
                init(self, *args, **kwargs)

            return wrapper

        @dataclass(init=False)
        class Regional(AbstractCapability[None]):
            region: str = 'unset'

            @region_default
            def __init__(self, region: str, rate: 'Decimal | None' = None) -> None:
                self.region = region

        schema = AgentSpec.model_json_schema_with_capabilities([ThisRet, Regional])
        assert [key for key in schema['$defs'] if key.endswith(('_ThisRet', '_Regional'))] == []
        name_only: dict[str, JsonValue] = {'model': 'test', 'capabilities': ['ThisRet', 'Regional']}
        assert list(validator_for(schema)(schema).iter_errors(name_only)) == []
        capabilities = Agent.from_spec(
            name_only, custom_capability_types=[ThisRet, Regional]
        ).root_capability.capabilities
        assert [c.n for c in capabilities if isinstance(c, ThisRet)] == [0]
        assert [c.region for c in capabilities if isinstance(c, Regional)] == ['eu']

    @pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
    def test_type_checking_only_hint_definition_name_collision_capability_schema(self):
        """A parameter type named like a definition the agent spec schema finds by name keeps the name-only entry.

        Its definitions would otherwise be renamed, so `model_settings` and nested capabilities would lose their schema.
        Not a VCR test: schema generation runs before any model request.
        """

        class ModelSettings(TypedDict, total=False):
            temperature_bias: float

        class CapabilitySpec(TypedDict, total=False):
            label: str

        @dataclass
        class UsesSettings(AbstractCapability[None]):
            settings: ModelSettings | None = None
            rate: 'Decimal | None' = None

        @dataclass
        class UsesSpec(AbstractCapability[None]):
            spec: CapabilitySpec | None = None
            rate: 'Decimal | None' = None

        schema = AgentSpec.model_json_schema_with_capabilities([UsesSettings, UsesSpec])
        assert [key for key in schema['$defs'] if key.endswith(('_UsesSettings', '_UsesSpec'))] == []
        validator = validator_for(schema)(schema)
        for spec in [
            {'model': 'test', 'model_settings': {'temperature': 0.5, 'anthropic_thinking': {'type': 'enabled'}}},
            {
                'model': 'test',
                'capabilities': ['UsesSettings', {'PrefixTools': {'prefix': 'p', 'capability': 'UsesSpec'}}],
            },
        ]:
            assert list(validator.iter_errors(spec)) == []

    def test_type_checking_only_hint_inherited_from_spec_schema(self):
        """A class whose `__init__` hints don't all resolve keeps the schema of the `from_spec` override it inherits.

        Not a VCR test: schema generation runs before any model request.
        """

        @dataclass
        class Limited(AbstractCapability[None]):
            limit: int = 3

            @classmethod
            def from_spec(cls, limit: int = 3) -> Self:
                return cls(limit=limit)  # pragma: no cover

        @dataclass
        class PricedLimited(Limited):
            rate: 'Decimal | None' = None

        schema = AgentSpec.model_json_schema_with_capabilities([PricedLimited])
        assert {key: schema['$defs'][key] for key in schema['$defs'] if key.endswith('_PricedLimited')} == snapshot(
            {
                'short_spec_PricedLimited': {
                    'additionalProperties': False,
                    'properties': {'PricedLimited': {'title': 'Pricedlimited', 'type': 'integer'}},
                    'required': ['PricedLimited'],
                    'title': 'short_spec_PricedLimited',
                    'type': 'object',
                }
            }
        )

    def test_no_params_class(self):
        class NoParams:
            def __init__(self): ...  # pragma: no cover

        registry = {'NoParams': NoParams}
        types = build_schema_types(registry)
        # Should include the Literal[name] form
        assert len(types) >= 1

    def test_single_param_class(self):
        class SingleParam:
            def __init__(self, x: int): ...  # pragma: no cover

        registry = {'SingleParam': SingleParam}
        types = build_schema_types(registry)
        assert len(types) >= 1

    def test_multi_param_class(self):
        class MultiParam:
            def __init__(self, x: int, y: str): ...  # pragma: no cover

        registry = {'MultiParam': MultiParam}
        types = build_schema_types(registry)
        assert len(types) >= 1

    def test_dataclass_target_omits_non_init_annotations(self):
        """A class target's `ClassVar` and `init=False` annotations name no parameter, so no spec form takes them.

        Evals pass an evaluator class itself as its schema target.
        """

        @dataclass
        class Stateful:
            kind: ClassVar[str] = 'stateful'
            threshold: int
            label: str = 'x'
            derived: str = field(init=False)

        types = build_schema_types({'Stateful': Stateful})
        assert [TypeAdapter(t).json_schema() for t in types] == snapshot(
            [
                {
                    'additionalProperties': False,
                    'properties': {'Stateful': {'title': 'Stateful', 'type': 'integer'}},
                    'required': ['Stateful'],
                    'title': 'short_spec_Stateful',
                    'type': 'object',
                },
                {
                    '$defs': {
                        'spec_params_Stateful': {
                            'additionalProperties': False,
                            'properties': {
                                'threshold': {'title': 'Threshold', 'type': 'integer'},
                                'label': {'title': 'Label', 'type': 'string'},
                            },
                            'required': ['threshold'],
                            'title': 'spec_params_Stateful',
                            'type': 'object',
                        }
                    },
                    'additionalProperties': False,
                    'properties': {'Stateful': {'$ref': '#/$defs/spec_params_Stateful'}},
                    'required': ['Stateful'],
                    'title': 'spec_Stateful',
                    'type': 'object',
                },
            ]
        )

    def test_variadic_keyword_dataclass_target_omits_classvar(self):
        """A class target whose `__init__` takes `**kwargs` keeps every field in its schema, `init=False` included.

        `**kwargs` can take any field, but never a `ClassVar`. Each field is required, since the signature gives no
        defaults: https://github.com/pydantic/pydantic-ai/issues/13490.
        """

        @dataclass
        class Stateful:
            kind: ClassVar[str] = 'stateful'
            threshold: int
            derived: str = field(default='', init=False)

            def __init__(self, **kwargs: object) -> None: ...  # pragma: no cover

        types = build_schema_types({'Stateful': Stateful})
        assert [TypeAdapter(t).json_schema() for t in types] == snapshot(
            [
                {'const': 'Stateful', 'type': 'string'},
                {
                    '$defs': {
                        'spec_params_Stateful': {
                            'additionalProperties': False,
                            'properties': {
                                'threshold': {'title': 'Threshold', 'type': 'integer'},
                                'derived': {'title': 'Derived', 'type': 'string'},
                            },
                            'required': ['threshold', 'derived'],
                            'title': 'spec_params_Stateful',
                            'type': 'object',
                        }
                    },
                    'additionalProperties': False,
                    'properties': {'Stateful': {'$ref': '#/$defs/spec_params_Stateful'}},
                    'required': ['Stateful'],
                    'title': 'spec_Stateful',
                    'type': 'object',
                },
            ]
        )

    def test_custom_schema_target(self):
        def my_factory(name: str, count: int = 1) -> None: ...  # pragma: no cover

        registry = {'MyClass': object}
        types = build_schema_types(
            registry,
            get_schema_target=lambda c: my_factory,
        )
        assert len(types) >= 1

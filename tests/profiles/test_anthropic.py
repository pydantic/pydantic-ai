"""Tests for Anthropic JSON schema transformer.

The AnthropicJsonSchemaTransformer handles schema transformation based on the strict parameter:
- strict=True: Calls Anthropic's transform_schema() which adds additionalProperties
  and moves unsupported constraints to descriptions
- strict=False/None: Does not call transform_schema()

In all cases, title and $schema fields are removed by the base transformer.

The is_strict_compatible flag is set based on the strict parameter:
- strict=True → is_strict_compatible=True
- strict=False/None → is_strict_compatible=False

See: https://docs.claude.com/en/docs/build-with-claude/structured-outputs
"""

from __future__ import annotations as _annotations

import warnings
from enum import Enum, IntEnum
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field

from pydantic_ai import BoolCriteria, Choices, UseEnumMemberDocstrings
from pydantic_ai._json_schema import JsonSchema
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import GenerateToolJsonSchema

from .._inline_snapshot import Is, snapshot
from ..conftest import try_import

with try_import() as imports_successful:
    from anthropic import AsyncAnthropicBedrock, AsyncAnthropicGoogleCloud

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.native_tools import (
        AdvisorTool,
        CodeExecutionTool,
        MCPServerTool,
        MemoryTool,
        WebFetchTool,
        WebSearchTool,
    )
    from pydantic_ai.native_tools._tool_search import ToolSearchTool
    from pydantic_ai.profiles.anthropic import anthropic_model_profile
    from pydantic_ai.providers.anthropic import (
        AnthropicJsonSchemaTransformer,
        AnthropicProvider,
        _ClaudeAPIJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.gateway import gateway_provider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
]


# =============================================================================
# Transformer Tests - strict=True (transformation enabled)
# =============================================================================


def test_strict_true_simple_schema():
    """With strict=True, simple schemas are transformed (additionalProperties added, title removed)."""

    class Person(BaseModel):
        name: str
        age: int

    transformer = AnthropicJsonSchemaTransformer(Person.model_json_schema(), strict=True)
    transformed = transformer.walk()

    assert transformer.is_strict_compatible is True
    assert transformed == snapshot(
        {
            'type': 'object',
            'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}},
            'additionalProperties': False,
            'required': ['name', 'age'],
        }
    )


def test_strict_true_schema_with_constraints():
    """With strict=True, schemas with constraints are transformed (constraints moved to description)."""

    class User(BaseModel):
        username: Annotated[str, Field(min_length=3)]
        email: Annotated[str, Field(pattern=r'^[\w\.-]+@[\w\.-]+\.\w+$')]

    original_schema = User.model_json_schema()
    transformer = AnthropicJsonSchemaTransformer(original_schema, strict=True)
    transformed = transformer.walk()

    assert transformer.is_strict_compatible is True
    assert original_schema == snapshot(
        {
            'properties': {
                'username': {'minLength': 3, 'title': 'Username', 'type': 'string'},
                'email': {'pattern': '^[\\w\\.-]+@[\\w\\.-]+\\.\\w+$', 'title': 'Email', 'type': 'string'},
            },
            'required': ['username', 'email'],
            'title': 'User',
            'type': 'object',
        }
    )
    # Anthropic's transform_schema() moves unsupported constraints to description
    assert transformed == snapshot(
        {
            'type': 'object',
            'properties': {
                'username': {'type': 'string', 'description': '{minLength: 3}'},
                'email': {'type': 'string', 'description': '{pattern: ^[\\w\\.-]+@[\\w\\.-]+\\.\\w+$}'},
            },
            'additionalProperties': False,
            'required': ['username', 'email'],
        }
    )


def test_strict_true_nested_model():
    """With strict=True, nested models are transformed."""

    class Address(BaseModel):
        street: str
        city: str

    class Person(BaseModel):
        name: str
        address: Address

    transformer = AnthropicJsonSchemaTransformer(Person.model_json_schema(), strict=True)
    transformed = transformer.walk()

    assert transformer.is_strict_compatible is True
    assert transformed == snapshot(
        {
            '$defs': {
                'Address': {
                    'type': 'object',
                    'properties': {'street': {'type': 'string'}, 'city': {'type': 'string'}},
                    'additionalProperties': False,
                    'required': ['street', 'city'],
                }
            },
            'type': 'object',
            'properties': {'name': {'type': 'string'}, 'address': {'$ref': '#/$defs/Address'}},
            'additionalProperties': False,
            'required': ['name', 'address'],
        }
    )


class Area(UseEnumMemberDocstrings, str, Enum):  # noqa: UP042
    billing = 'billing'
    """Charges and invoices."""
    bug = 'bug'
    """Something is broken."""


class Priority(UseEnumMemberDocstrings, IntEnum):
    low = 1
    """Can wait a week."""
    high = 2
    """Needs attention today."""


class Weight(UseEnumMemberDocstrings, Enum):
    half = 0.5
    """Half the usual weight."""
    unknown = 'unknown'
    """Not weighed yet."""


def _enum_schema(type_: str, value: str | int | float, *, description: str | None = None) -> dict[str, Any]:
    """Expected literal constraint from `AnthropicJsonSchemaTransformer`: keeps `type` beside `enum` on 1.x and 2.x."""
    schema: dict[str, Any] = {'type': type_, 'enum': [value]}
    if description is not None:
        schema['description'] = description
    return schema


def test_strict_true_described_options():
    """With strict=True, untyped `const` options become one-value `enum`s.

    Described enums, `Choices` and `BoolCriteria` all render their options this way. Before SDK 2.7.0,
    Anthropic's `transform_schema()` raises on an option without a `type`, and moves a `const` into the
    description, which would leave the option unconstrained. A unit test: `walk()` runs `transform_schema()`
    on the generated schema, which is where the error was raised, so no request is needed.
    """

    class Ticket(BaseModel):
        area: Area
        priority: Priority
        weight: Weight
        team: Annotated[str, Choices({'finance': 'Money matters.', 'eng': 'Engineering.'})]
        urgent: Annotated[bool, BoolCriteria(true='The customer is blocked.', false='The customer can wait.')]

    schema = Ticket.model_json_schema(schema_generator=GenerateToolJsonSchema)
    transformer = AnthropicJsonSchemaTransformer(schema, strict=True)
    transformed = transformer.walk()

    assert transformed == snapshot(
        {
            '$defs': {
                'Area': {
                    'anyOf': [
                        Is(_enum_schema('string', 'billing', description='Charges and invoices.')),
                        Is(_enum_schema('string', 'bug', description='Something is broken.')),
                    ]
                },
                'Priority': {
                    'anyOf': [
                        Is(_enum_schema('integer', 1, description='Can wait a week.')),
                        Is(_enum_schema('integer', 2, description='Needs attention today.')),
                    ]
                },
                'Weight': {
                    'anyOf': [
                        Is(_enum_schema('number', 0.5, description='Half the usual weight.')),
                        Is(_enum_schema('string', 'unknown', description='Not weighed yet.')),
                    ]
                },
            },
            'type': 'object',
            'properties': {
                'area': {'$ref': '#/$defs/Area'},
                'priority': {'$ref': '#/$defs/Priority'},
                'weight': {'$ref': '#/$defs/Weight'},
                'team': {
                    'anyOf': [
                        Is(_enum_schema('string', 'finance', description='Money matters.')),
                        Is(_enum_schema('string', 'eng', description='Engineering.')),
                    ]
                },
                'urgent': {
                    'anyOf': [
                        Is(_enum_schema('boolean', True, description='The customer is blocked.')),
                        Is(_enum_schema('boolean', False, description='The customer can wait.')),
                    ]
                },
            },
            'additionalProperties': False,
            'required': ['area', 'priority', 'weight', 'team', 'urgent'],
        }
    )


def test_strict_true_typed_const():
    """With strict=True, a typed `const` becomes a one-value `enum`.

    Pydantic emits a typed `const` for a single-value `Literal`, including a tagged union's discriminator.
    Before SDK 2.7.0, Anthropic's `transform_schema()` moves a `const` into the description, which would leave
    the model free to return any tag. A unit test: `walk()` runs `transform_schema()`, where the constraint
    was lost, and the request a recording would capture doesn't show whether the model was held to it.
    """

    class Cat(BaseModel):
        kind: Literal['cat']

    class Dog(BaseModel):
        kind: Literal['dog']

    class Pet(BaseModel):
        pet: Annotated[Cat | Dog, Field(discriminator='kind')]
        legs: Literal[4]

    transformer = AnthropicJsonSchemaTransformer(Pet.model_json_schema(), strict=True)
    transformed = transformer.walk()

    assert transformed == snapshot(
        {
            '$defs': {
                'Cat': {
                    'type': 'object',
                    'properties': {'kind': Is(_enum_schema('string', 'cat'))},
                    'additionalProperties': False,
                    'required': ['kind'],
                },
                'Dog': {
                    'type': 'object',
                    'properties': {'kind': Is(_enum_schema('string', 'dog'))},
                    'additionalProperties': False,
                    'required': ['kind'],
                },
            },
            'type': 'object',
            'properties': {
                'pet': {
                    'anyOf': [{'$ref': '#/$defs/Cat'}, {'$ref': '#/$defs/Dog'}],
                    'description': "{discriminator: {'mapping': {'cat': '#/$defs/Cat', 'dog': '#/$defs/Dog'}, 'propertyName': 'kind'}}",
                },
                'legs': Is(_enum_schema('integer', 4)),
            },
            'additionalProperties': False,
            'required': ['pet', 'legs'],
        }
    )


def test_strict_true_string_enum_keeps_type():
    """With strict=True, an `enum` of strings keeps its `type`, so the model answers a string.

    From SDK 2.x, `transform_schema()` drops the `type` beside an `enum`, and given `{'enum': ['1', '2', '3']}`
    `claude-haiku-5-5` answers `2`, which fails validation. `AnthropicJsonSchemaTransformer` puts the `type` back for
    all Anthropic clients so 2.x matches locked 1.x. Unit (not VCR): the SDK version decides the schema, and the locked
    SDK keeps the `type`; `tests/models/anthropic/test_strict_schema_warning.py` simulates 2.x on the locked SDK too.
    """

    class Clearance(BaseModel):
        device_class: Literal['1', '2', '3'] | None

    expected = snapshot(
        {
            'type': 'object',
            'properties': {'device_class': {'anyOf': [{'type': 'string', 'enum': ['1', '2', '3']}, {'type': 'null'}]}},
            'additionalProperties': False,
            'required': ['device_class'],
        }
    )

    assert AnthropicJsonSchemaTransformer(Clearance.model_json_schema(), strict=True).walk() == expected
    assert _ClaudeAPIJsonSchemaTransformer(Clearance.model_json_schema(), strict=True).walk() == expected


# =============================================================================
# Transformer Tests - strict=False (transformation disabled)
# =============================================================================


def test_strict_false_preserves_schema():
    """With strict=False, schemas are not transformed (only title/$schema removed)."""

    class User(BaseModel):
        username: Annotated[str, Field(min_length=3)]
        age: int

    original_schema = User.model_json_schema()
    transformer = AnthropicJsonSchemaTransformer(original_schema, strict=False)
    transformed = transformer.walk()

    assert transformer.is_strict_compatible is False
    # Constraints preserved, title removed
    assert transformed == snapshot(
        {
            'type': 'object',
            'properties': {
                'username': {'minLength': 3, 'type': 'string'},
                'age': {'type': 'integer'},
            },
            'required': ['username', 'age'],
        }
    )


# =============================================================================
# Transformer Tests - strict=None (transformation disabled, default case)
# =============================================================================


def test_strict_none_preserves_schema():
    """With strict=None (default), schemas are not transformed (only title/$schema removed)."""

    class User(BaseModel):
        username: Annotated[str, Field(min_length=3)]
        age: int

    transformer = AnthropicJsonSchemaTransformer(User.model_json_schema(), strict=None)
    transformed = transformer.walk()

    assert transformer.is_strict_compatible is False
    # Constraints preserved, title removed
    assert transformed == snapshot(
        {
            'type': 'object',
            'properties': {
                'username': {'minLength': 3, 'type': 'string'},
                'age': {'type': 'integer'},
            },
            'required': ['username', 'age'],
        }
    )


def test_strict_none_simple_schema():
    """With strict=None, simple schemas are not transformed (only title/$schema removed)."""

    class Person(BaseModel):
        name: str
        age: int

    transformer = AnthropicJsonSchemaTransformer(Person.model_json_schema(), strict=None)
    transformed = transformer.walk()

    assert transformer.is_strict_compatible is False
    # No additionalProperties added, title removed
    assert transformed == snapshot(
        {
            'type': 'object',
            'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}},
            'required': ['name', 'age'],
        }
    )


# =============================================================================
# Transformer Tests - draft-07 `definitions`
# =============================================================================


def _tree_schema(definitions_key: Literal['$defs', 'definitions']) -> JsonSchema:
    """A schema with a recursive subschema and a `const`, both kept under `definitions_key`.

    zod v4, through the MCP TypeScript SDK, keeps recursive subschemas under draft-07 `definitions`.
    """
    ref = f'#/{definitions_key}/'
    return {
        'type': 'object',
        'properties': {'root': {'$ref': f'{ref}Node'}, 'kind': {'$ref': f'{ref}Kind'}},
        'required': ['root', 'kind'],
        definitions_key: {
            'Node': {
                'type': 'object',
                'title': 'Node',
                'properties': {
                    'name': {'type': 'string'},
                    'children': {'type': 'array', 'items': {'$ref': f'{ref}Node'}},
                },
                'required': ['name', 'children'],
            },
            'Kind': {'type': 'string', 'const': 'tree'},
        },
    }


def test_strict_true_draft07_definitions():
    """With strict=True, a root draft-07 `definitions` is transformed like `$defs`, so every `$ref` still resolves.

    Anthropic's `transform_schema()` keeps `$defs`, but moves `definitions`, like any keyword it doesn't support,
    into the description. A unit test: the loss happens in `walk()`, before any request is built.
    """
    transformed = _ClaudeAPIJsonSchemaTransformer(_tree_schema('definitions'), strict=True).walk()

    assert transformed == AnthropicJsonSchemaTransformer(_tree_schema('$defs'), strict=True).walk()
    assert transformed == snapshot(
        {
            '$defs': {
                'Node': {
                    'type': 'object',
                    'properties': {
                        'name': {'type': 'string'},
                        'children': {'type': 'array', 'items': {'$ref': '#/$defs/Node'}},
                    },
                    'additionalProperties': False,
                    'required': ['name', 'children'],
                },
                'Kind': {'type': 'string', 'enum': ['tree']},
            },
            'type': 'object',
            'properties': {'root': {'$ref': '#/$defs/Node'}, 'kind': {'$ref': '#/$defs/Kind'}},
            'additionalProperties': False,
            'required': ['root', 'kind'],
        }
    )


def test_strict_true_draft07_definitions_name_collision():
    """With strict=True, a `definitions` entry named like a `$defs` entry gets a fresh name, and its `$ref`s follow.

    Anthropic rejects a strict schema that has both `$defs` and `definitions`, so they can't stay apart. The fresh
    name skips names `definitions` itself uses, and a JSON pointer `$ref` into an entry keeps its path. Every entry
    moves, `Spare`, which nothing points into, included. A `$ref` to a name `definitions` doesn't have is left as
    written, rather than bound to the `$defs` entry of that name.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'count': {'$ref': '#/$defs/W'},
            'point': {'$ref': '#/definitions/W'},
            'label': {'$ref': '#/definitions/W/properties/x'},
            'flag': {'$ref': '#/definitions/W_1'},
            'gone': {'$ref': '#/definitions/V'},
        },
        'required': ['count', 'point', 'label', 'flag', 'gone'],
        '$defs': {'W': {'type': 'integer'}, 'V': {'type': 'number'}},
        'definitions': {
            'W': {'type': 'object', 'properties': {'x': {'type': 'string'}}, 'required': ['x']},
            'W_1': {'type': 'boolean'},
            'Spare': {'type': 'null'},
        },
    }

    transformed = _ClaudeAPIJsonSchemaTransformer(schema, strict=True).walk()

    assert transformed == snapshot(
        {
            '$defs': {
                'W': {'type': 'integer'},
                'W_2': {
                    'type': 'object',
                    'properties': {'x': {'type': 'string'}},
                    'additionalProperties': False,
                    'required': ['x'],
                },
                'W_1': {'type': 'boolean'},
                'Spare': {'type': 'null'},
                'V': {'type': 'number'},
            },
            'type': 'object',
            'properties': {
                'count': {'$ref': '#/$defs/W'},
                'point': {'$ref': '#/$defs/W_2'},
                'label': {'$ref': '#/$defs/W_2/properties/x'},
                'flag': {'$ref': '#/$defs/W_1'},
                'gone': {'$ref': '#/definitions/V'},
            },
            'additionalProperties': False,
            'required': ['count', 'point', 'label', 'flag', 'gone'],
        }
    )


def test_strict_true_draft07_definitions_escaped_name():
    """A moved `definitions` entry whose name contains `/` and `~` keeps them escaped in its `$ref`s' JSON pointers.

    A unit test: the `$ref`s are repointed in `walk()`, before any request is built.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'item': {'$ref': '#/definitions/a~1b~0c'},
            'label': {'$ref': '#/definitions/a~1b~0c/properties/x'},
        },
        'required': ['item', 'label'],
        'definitions': {'a/b~c': {'type': 'object', 'properties': {'x': {'type': 'string'}}, 'required': ['x']}},
    }

    assert _ClaudeAPIJsonSchemaTransformer(schema, strict=True).walk() == snapshot(
        {
            '$defs': {
                'a/b~c': {
                    'type': 'object',
                    'properties': {'x': {'type': 'string'}},
                    'additionalProperties': False,
                    'required': ['x'],
                }
            },
            'type': 'object',
            'properties': {
                'item': {'$ref': '#/$defs/a~1b~0c'},
                'label': {'$ref': '#/$defs/a~1b~0c/properties/x'},
            },
            'additionalProperties': False,
            'required': ['item', 'label'],
        }
    )


def test_strict_true_unreferenced_draft07_definitions():
    """With strict=True, a root `definitions` that no `$ref` outside it points into is left to `transform_schema()`.

    It moves into the description, which Anthropic accepts. Under `$defs`, its untyped entry would make
    `transform_schema()` raise.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'name': {'type': 'string'}},
        'required': ['name'],
        'definitions': {'Anything': {}, 'Alias': {'$ref': '#/definitions/Anything'}},
    }

    assert _ClaudeAPIJsonSchemaTransformer(schema, strict=True).walk() == snapshot(
        {
            'type': 'object',
            'properties': {'name': {'type': 'string'}},
            'additionalProperties': False,
            'required': ['name'],
            'description': "{definitions: {'Anything': {}, 'Alias': {'$ref': '#/definitions/Anything'}}}",
        }
    )


def test_strict_true_referenced_untyped_draft07_definition():
    """With strict=True, a referenced `definitions` entry `transform_schema()` can't type keeps the schema as written.

    Under `$defs`, `transform_schema()` rejects `{}`. Left in place, `definitions` folds into the description and its
    `$ref` dangles, which Anthropic accepts in a tool the model gets without `strict`, and rejects with a 400 in a tool
    sent with it. A unit test: the fallback happens in `walk()`, and the models whose requests go out without `strict`
    can't be recorded here.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'value': {'$ref': '#/definitions/Anything'}},
        'required': ['value'],
        'definitions': {'Anything': {}},
    }

    assert _ClaudeAPIJsonSchemaTransformer(schema, strict=True).walk() == snapshot(
        {
            'type': 'object',
            'properties': {'value': {'$ref': '#/definitions/Anything'}},
            'additionalProperties': False,
            'required': ['value'],
            'description': "{definitions: {'Anything': {}}}",
        }
    )


@pytest.mark.parametrize(
    ('entry', 'description'),
    [
        pytest.param('x', "{definitions: {'Bad': 'x'}}", id='str'),
        pytest.param({'type': 5}, "{definitions: {'Bad': {'type': 5}}}", id='int-type'),
        pytest.param([1], "{definitions: {'Bad': [1]}}", id='list'),
        pytest.param(None, "{definitions: {'Bad': None}}", id='none'),
        pytest.param(3, "{definitions: {'Bad': 3}}", id='int'),
    ],
)
def test_strict_true_referenced_malformed_draft07_definition(entry: object, description: str):
    """With strict=True, a referenced `definitions` entry that isn't a schema keeps the schema as written.

    Under `$defs`, the walk rejects such an entry with `UserError`. Left in place, `definitions` folds into the
    description and its `$ref` dangles. A unit test: the fallback happens in `walk()`, and the models whose requests go
    out without `strict` can't be recorded here.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'a': {'$ref': '#/definitions/Bad'}},
        'required': ['a'],
        'definitions': {'Bad': entry},
    }

    assert _ClaudeAPIJsonSchemaTransformer(schema, strict=True).walk() == {
        'type': 'object',
        'properties': {'a': {'$ref': '#/definitions/Bad'}},
        'additionalProperties': False,
        'required': ['a'],
        'description': description,
    }


def test_strict_true_draft07_definitions_fallback_raises_as_written_error():
    """When the schema as written also fails `transform_schema()`, the fallback raises that error.

    A unit test: the error is raised in `walk()`, before any request is built.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'value': {'$ref': '#/definitions/Anything'}, 'extra': {}},
        'required': ['value', 'extra'],
        'definitions': {'Anything': {}},
    }

    with pytest.raises(ValueError, match="Schema must have a 'type', 'anyOf', 'oneOf', or 'allOf' field"):
        _ClaudeAPIJsonSchemaTransformer(schema, strict=True).walk()


@pytest.mark.parametrize('strict', [False, None])
def test_draft07_definitions_kept_without_strict(strict: bool | None):
    """Without strict=True, a root draft-07 `definitions` is left as written."""
    transformed = _ClaudeAPIJsonSchemaTransformer(_tree_schema('definitions'), strict=strict).walk()

    assert transformed == _tree_schema('definitions')


@pytest.mark.parametrize('strict', [None, False, True])
@pytest.mark.parametrize('root', [[1, 2], 'x', None], ids=['list', 'str', 'none'])
def test_malformed_root_raises_user_error(root: object, strict: bool | None):
    """A root that isn't an object or a boolean raises `JsonSchemaTransformer`'s `UserError`, whatever `strict` is.

    Such a root can arrive from a plain-dict tool schema. A unit test: the error is raised in the constructor, before
    any request is built.
    """
    with pytest.raises(UserError, match='Invalid JSON Schema at `<root>`: a schema must be an object or a boolean'):
        _ClaudeAPIJsonSchemaTransformer(root, strict=strict)  # pyright: ignore[reportArgumentType]


def test_strict_true_draft07_definitions_subclass_overrides():
    """A subclass's `transform` and `_handle_object` overrides apply to moved `definitions` as they do to `$defs`.

    A unit test: the overrides run in `walk()`, before any request is built.
    """

    class Marking(_ClaudeAPIJsonSchemaTransformer):
        def transform(self, schema: JsonSchema) -> JsonSchema:
            schema = super().transform(schema)
            if schema.get('type') == 'string':
                schema['description'] = 'marked by transform'
            return schema

        def _handle_object(self, schema: JsonSchema) -> JsonSchema:
            schema = super()._handle_object(schema)
            schema['description'] = 'marked by _handle_object'
            return schema

    transformed = Marking(_tree_schema('definitions'), strict=True).walk()

    assert transformed == Marking(_tree_schema('$defs'), strict=True).walk()
    node = transformed['$defs']['Node']
    assert (transformed['description'], node['description'], node['properties']['name']['description']) == snapshot(
        ('marked by _handle_object', 'marked by _handle_object', 'marked by transform')
    )


def test_strict_true_draft07_definitions_subclass_constructor():
    """A subclass whose constructor takes other arguments keeps the schema as written.

    A unit test: the moved schema's transformer is built in `walk()`, before any request is built.
    """

    class NeedsMarker(_ClaudeAPIJsonSchemaTransformer):
        def __init__(self, schema: JsonSchema, *, marker: str, strict: bool | None = None):
            super().__init__(schema, strict=strict)
            self.marker = marker

    schema = _tree_schema('definitions')

    assert (
        NeedsMarker(schema, marker='x', strict=True).walk()
        == AnthropicJsonSchemaTransformer(schema, strict=True).walk()
    )


# =============================================================================
# Transformer Tests - dict field warnings
# =============================================================================


def test_strict_true_warns_on_dict_fields():
    """With strict=True, dict fields (additionalProperties with schema) emit a warning."""
    schema = {'type': 'object', 'additionalProperties': {'type': 'string'}}
    with pytest.warns(UserWarning, match='`dict` fields are not supported by Anthropic in strict mode'):
        AnthropicJsonSchemaTransformer(schema, strict=True).walk()


def test_strict_false_no_warning_on_dict_fields():
    """With strict=False, dict fields do not emit a warning."""
    schema = {'type': 'object', 'additionalProperties': {'type': 'string'}}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        AnthropicJsonSchemaTransformer(schema, strict=False).walk()


def test_strict_none_no_warning_on_dict_fields():
    """With strict=None (the default), dict fields do not emit a warning."""
    schema = {'type': 'object', 'additionalProperties': {'type': 'string'}}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        AnthropicJsonSchemaTransformer(schema, strict=None).walk()


def test_strict_true_warns_on_basemodel_with_dict_field():
    """With strict=True, a BaseModel containing a dict field emits a warning."""

    class ModelWithDict(BaseModel):
        name: str
        metadata: dict[str, str]

    schema = ModelWithDict.model_json_schema()
    with pytest.warns(UserWarning, match='`dict` fields are not supported by Anthropic in strict mode'):
        AnthropicJsonSchemaTransformer(schema, strict=True).walk()


def test_strict_true_warns_on_any_dict_field():
    """With strict=True, dict[str, Any] fields (additionalProperties: true) emit a warning."""
    schema = {'type': 'object', 'additionalProperties': True}
    with pytest.warns(UserWarning, match='`dict` fields are not supported by Anthropic in strict mode'):
        AnthropicJsonSchemaTransformer(schema, strict=True).walk()


def test_strict_true_warns_on_basemodel_with_any_dict_field():
    """With strict=True, a BaseModel containing a dict[str, Any] field emits a warning."""

    class ModelWithAnyDict(BaseModel):
        name: str
        metadata: dict[str, Any]

    schema = ModelWithAnyDict.model_json_schema()
    with pytest.warns(UserWarning, match='`dict` fields are not supported by Anthropic in strict mode'):
        AnthropicJsonSchemaTransformer(schema, strict=True).walk()


def _dict_field_warnings(transformer: AnthropicJsonSchemaTransformer) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        transformer.walk()
    return [str(warning.message) for warning in caught]


@pytest.mark.parametrize(
    ('properties', 'definitions', 'warned'),
    [
        pytest.param({}, {'A': {'type': 'object', 'additionalProperties': True}, 'B': {}}, 0, id='dict-in-entry'),
        pytest.param({'m': {'type': 'object', 'additionalProperties': True}}, {'B': {}}, 1, id='dict-outside'),
    ],
)
def test_strict_true_unmoved_draft07_definitions_dict_field_warnings(
    properties: JsonSchema, definitions: JsonSchema, warned: int
):
    """`definitions` that can't move leave the warnings to the schema as written, whose `definitions` aren't walked.

    A unit test: the warnings are emitted in `walk()`, before any request is built.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {**properties, **{name: {'$ref': f'#/definitions/{name}'} for name in definitions}},
        'definitions': definitions,
    }

    emitted = _dict_field_warnings(_ClaudeAPIJsonSchemaTransformer(schema, strict=True))

    assert emitted == _dict_field_warnings(AnthropicJsonSchemaTransformer(schema, strict=True))
    assert len(emitted) == warned


def test_strict_true_moved_draft07_definitions_dict_field_warning():
    """A `dict` field in a moved `definitions` entry emits one warning, as it does under `$defs`.

    A unit test: the warning is emitted in `walk()`, before any request is built.
    """
    entry: JsonSchema = {'type': 'object', 'additionalProperties': True}
    moved: JsonSchema = {
        'type': 'object',
        'properties': {'a': {'$ref': '#/definitions/A'}},
        'definitions': {'A': entry},
    }
    written: JsonSchema = {'type': 'object', 'properties': {'a': {'$ref': '#/$defs/A'}}, '$defs': {'A': entry}}

    emitted = _dict_field_warnings(_ClaudeAPIJsonSchemaTransformer(moved, strict=True))

    assert emitted == _dict_field_warnings(AnthropicJsonSchemaTransformer(written, strict=True))
    assert len(emitted) == 1


# =============================================================================
# Model Profile Tests
# =============================================================================


def test_model_profile_supported_model():
    """Models that support structured outputs have supports_json_schema_output=True."""
    profile = anthropic_model_profile('claude-sonnet-4-5')
    assert profile is not None
    assert profile.get('supports_json_schema_output', False) is True


def test_model_profile_unsupported_model():
    """Models that don't support structured outputs have supports_json_schema_output=False."""
    profile = anthropic_model_profile('claude-sonnet-4-0')
    assert profile is not None
    assert profile.get('supports_json_schema_output', False) is False


def test_model_profile_opus():
    """Opus 4.1 supports structured outputs."""
    profile = anthropic_model_profile('claude-opus-4-1')
    assert profile is not None
    assert profile.get('supports_json_schema_output', False) is True


@pytest.mark.parametrize(
    'model_name',
    [
        'claude-fable-5',
        'claude-mythos-5',
        'claude-mythos-preview',
        'claude-sonnet-4-6',
        'claude-opus-4-6',
        'claude-opus-4-7',
        'claude-opus-4-8',
    ],
)
def test_model_profile_supports_dynamic_filtering(model_name: str):
    profile = anthropic_model_profile(model_name)
    assert profile is not None
    assert profile.get('anthropic_supports_dynamic_filtering') is True


@pytest.mark.parametrize('model_name', ['claude-haiku-4-5', 'claude-sonnet-4-5', 'claude-opus-4-5'])
def test_model_profile_does_not_support_dynamic_filtering(model_name: str):
    profile = anthropic_model_profile(model_name)
    assert profile is not None
    assert profile.get('anthropic_supports_dynamic_filtering') is False


def test_model_profile_fable_5():
    """Claude Fable 5 mirrors the Opus 4.8 capability set, minus fast speed.

    Capabilities verified live against the Anthropic API: it rejects sampling settings,
    budget-based thinking and `anthropic_speed='fast'`, and accepts adaptive thinking + `xhigh`
    effort + task budgets + json-schema output. It also accepts a forced `tool_choice` — 200 on
    both `{'type': 'any'}` and `{'type': 'tool'}`, on the GA and beta endpoints — and Anthropic's
    forcing-tool-use table lists only the 5.1 generation.
    """
    profile = anthropic_model_profile('claude-fable-5')
    assert profile is not None

    # Shared with the Opus 4.7 / 4.8 family
    assert profile.get('supports_json_schema_output') is True
    assert profile.get('anthropic_supports_adaptive_thinking') is True
    assert profile.get('anthropic_supports_effort') is True
    assert profile.get('anthropic_supports_xhigh_effort') is True
    assert profile.get('anthropic_disallows_budget_thinking') is True
    assert profile.get('anthropic_disallows_sampling_settings') is True
    assert profile.get('anthropic_supports_task_budgets') is True
    assert profile.get('anthropic_default_code_execution_tool_version') == '20260120'

    # Fable-5-specific divergence from the Opus mirror
    assert profile.get('anthropic_supports_fast_speed') is False


@pytest.mark.parametrize(
    ('model_name', 'thinks_by_default', 'always_thinks'),
    [
        ('claude-sonnet-4-6', False, False),
        ('claude-opus-4-8', False, False),
        ('claude-opus-5', True, False),
        ('claude-sonnet-5', True, False),
        ('claude-opus-5-5', True, True),
        ('claude-sonnet-5-5', True, False),
        ('claude-opus-5-6', True, True),
        ('claude-sonnet-5-6', True, True),
        ('claude-haiku-5-5', True, False),
        ('claude-fable-5', True, True),
        ('claude-fable-5-1', True, True),
        ('claude-fable-5-2', True, True),
        ('claude-mythos-5-1', True, True),
        ('claude-mythos-5-2', True, True),
        ('claude-mythos-preview', True, True),
    ],
)
def test_model_profile_thinking_defaults(model_name: str, thinks_by_default: bool, always_thinks: bool):
    """Which models think without a `thinking` setting, and which can't turn thinking off.

    Verified live for every model except Mythos. Haiku 5.5's adaptive default was verified with
    `anthropic_effort='high'` and no `thinking` parameter; the response included thinking tokens. Anthropic [documents
    Haiku 5.5 as adaptive-on by default](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide#configure-thinking)
    and accepts `thinking={'type': 'disabled'}` at effort `high` or below. With no `thinking` parameter,
    Claude Opus 5, Sonnet 5, Opus 5.5, Fable 5 and Fable 5.1 return thinking tokens where Sonnet 4.6 and Opus 4.8
    return none; Opus 5.5, Fable 5 and Fable 5.1 reject both `thinking={'type': 'disabled'}` and
    `{'type': 'between_tools'}` with a 400. Sonnet 5.5 rejects `disabled` but turns thinking off with `between_tools`.
    """
    profile = anthropic_model_profile(model_name)
    assert profile is not None
    assert profile.get('thinking_enabled_by_default') is thinks_by_default
    assert profile.get('thinking_always_enabled') is always_thinks
    assert profile.get('forced_tool_choice_disables_thinking') is True
    if thinks_by_default:
        assert profile.get('anthropic_supports_adaptive_thinking') is True


@pytest.mark.parametrize(
    ('model_name', 'supports_forcing'),
    [
        ('claude-fable-5-1', False),
        ('claude-mythos-5-1', False),
        ('claude-fable-5-2', False),
        ('claude-mythos-5-2', False),
        ('claude-fable-5', True),
        ('claude-mythos-5', True),
        ('claude-mythos-preview', True),
        ('claude-opus-5-5', False),
        ('claude-opus-5-6', False),
        ('claude-opus-5', True),
        ('claude-sonnet-5-5', False),
        ('claude-sonnet-5-6', False),
        ('claude-haiku-5-5', True),
        ('claude-sonnet-5', True),
    ],
)
def test_model_profile_forced_tool_choice(model_name: str, supports_forcing: bool):
    """The 5.1 and 5.2 generations, Opus 5.5, and Sonnet 5.5 reject a forced `tool_choice` outright.

    Anthropic's forcing-tool-use table names Claude Fable 5.1 and 5.2 and Claude Mythos 5.1 and 5.2, and the
    Opus 5.5 and Sonnet 5.5 migration guides list forced tool use among their breaking changes. Verified live:
    `claude-fable-5-1`, `claude-fable-5-2`, `claude-opus-5-5`, and `claude-sonnet-5-5` return a 400 for `{'type': 'any'}`
    and `{'type': 'tool'}` while `claude-fable-5`, `claude-opus-5`, and `claude-sonnet-5` return 200
    for both.
    The Mythos ids are Project Glasswing-only and unreachable with our credentials, so they follow
    the table.
    """
    profile = anthropic_model_profile(model_name)
    assert profile is not None
    assert profile.get('supports_forced_tool_choice') is supports_forcing


def test_model_profile_mythos_5():
    """Claude Mythos 5 is the safety-classifier-free twin of Claude Fable 5 and carries the same
    capability profile (Anthropic: 'Mythos 5 shares the same capabilities without the safety classifiers').

    Every capability is documented for Mythos 5 by name.
    """
    profile = anthropic_model_profile('claude-mythos-5')
    assert profile is not None

    # Identical to the Fable 5 / Opus 4.8 capability set
    assert profile.get('supports_json_schema_output') is True
    assert profile.get('anthropic_supports_adaptive_thinking') is True
    assert profile.get('anthropic_supports_effort') is True
    assert profile.get('anthropic_supports_xhigh_effort') is True
    assert profile.get('anthropic_disallows_budget_thinking') is True
    assert profile.get('anthropic_disallows_sampling_settings') is True
    assert profile.get('anthropic_supports_task_budgets') is True
    assert profile.get('anthropic_default_code_execution_tool_version') == '20260120'

    # Shared divergence from the Opus mirror (same as Fable 5)
    assert profile.get('anthropic_supports_fast_speed') is False


def test_model_profile_fable_5_1():
    """Claude Fable 5.1 carries Claude Fable 5's capability surface unchanged.

    Verified live against the Anthropic API by probing `claude-fable-5-1` side by side with
    `claude-fable-5`: both reject sampling settings, budget-based thinking, `thinking:
    {'type': 'disabled'}` and `anthropic_speed='fast'`, and both accept adaptive thinking,
    `low`/`high`/`xhigh`/`max` effort, task budgets, json-schema output, strict tools, tool
    search, the advisor tool, code execution `20260120`, web search/fetch `20260209`, a
    mid-conversation `system` entry, and `tool_addition` by reference.

    The pair diverges on forced `tool_choice`: `claude-fable-5-1` returns a 400 while
    `claude-fable-5` accepts forcing, so only 5.1 carries
    `supports_forced_tool_choice=False` — see `test_model_profile_forced_tool_choice`.
    """
    profile = anthropic_model_profile('claude-fable-5-1')
    assert profile == snapshot(
        {
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'thinking_tags': ('<thinking>', '</thinking>'),
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'supports_json_schema_output': True,
            'anthropic_supports_fast_speed': False,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'thinking_enabled_by_default': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_supports_adaptive_thinking': True,
            'anthropic_supports_effort': True,
            'anthropic_supports_dynamic_filtering': True,
            'anthropic_supports_xhigh_effort': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_budget_thinking': True,
            'anthropic_disallows_sampling_settings': True,
            'anthropic_disallows_temperature_with_top_p': False,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'anthropic_supports_task_budgets': True,
            'supports_forced_tool_choice': False,
            'anthropic_binds_thinking_blocks': True,
            'anthropic_max_output_tokens': 128000,
            'anthropic_max_strict_optional_parameters': 24,
            'anthropic_max_strict_tools': 20,
            'anthropic_max_strict_union_parameters': 16,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'tool_deferral_mode': 'standalone',
            'supported_native_tools': frozenset(
                {AdvisorTool, CodeExecutionTool, MCPServerTool, MemoryTool, ToolSearchTool, WebFetchTool, WebSearchTool}
            ),
        }
    )

    # Anthropic documents Mythos 5.1 as offering "the same capabilities" as Fable 5.1, with one
    # carve-out: "Claude Mythos 5.1 doesn't run this check" for thinking-block binding. It is
    # Project Glasswing-only and not reachable with our credentials, so the rest is the mirror.
    assert profile is not None
    assert anthropic_model_profile('claude-mythos-5-1') == {**profile, 'anthropic_binds_thinking_blocks': False}


def test_model_profile_fable_5_2():
    """Claude Fable 5.2 carries Claude Fable 5.1's capability surface plus fast mode.

    Verified live against the Anthropic API by probing `claude-fable-5-2` side by side with `claude-fable-5-1` and
    `claude-fable-5`. All three reject sampling settings, budget-based thinking, and `thinking: {'type': 'disabled'}`
    or `{'type': 'between_tools'}`, and accept `low`/`xhigh`/`max` effort, task budgets, json-schema output, strict
    tools, tool search, code execution `20260120`, web search `20260209`, on-demand compaction, a mid-conversation
    `system` entry, and `tool_addition` by reference. Like Fable 5.1 and unlike Fable 5, Fable 5.2 returns a 400 for
    a forced `tool_choice` and binds thinking blocks to the conversation prefix. Unlike both, it accepts
    `anthropic_speed='fast'`, and it returns the prefix-check 400 with `prefix_mismatch_behavior` unset on an account
    created before 31 August 2026, where Fable 5.1 replays the block.
    """
    profile = anthropic_model_profile('claude-fable-5-2')
    assert profile == {**(anthropic_model_profile('claude-fable-5-1') or {}), 'anthropic_supports_fast_speed': True}

    # Anthropic documents Mythos 5.2 as having "the same capabilities" as Fable 5.2, including fast mode and the
    # prefix check on every account. It is available only to verified organizations: our key gets a 404
    # `not_found_error` for `claude-mythos-5-2`.
    assert anthropic_model_profile('claude-mythos-5-2') == profile


def test_model_profile_sonnet_5():
    """Claude Sonnet 5 carries Sonnet 4.6's tool/schema/adaptive surface plus the Opus 4.7 / 4.8
    frontier flags (xhigh effort, task budgets, no budget-based thinking, no sampling settings).

    Capabilities verified live against the Anthropic API: it accepts adaptive thinking, `xhigh`
    effort, task budgets, json-schema output, tool search, dynamic filtering, and forced
    `tool_choice`, but rejects budget-based thinking, sampling settings, and `anthropic_speed='fast'`.
    """
    profile = anthropic_model_profile('claude-sonnet-5')
    assert profile is not None

    # Frontier flags shared with the Opus 4.7 / 4.8 family (new vs Sonnet 4.6)
    assert profile.get('supports_json_schema_output') is True
    assert profile.get('anthropic_supports_adaptive_thinking') is True
    assert profile.get('anthropic_supports_effort') is True
    assert profile.get('anthropic_supports_xhigh_effort') is True
    assert profile.get('anthropic_disallows_budget_thinking') is True
    assert profile.get('anthropic_disallows_sampling_settings') is True
    assert profile.get('anthropic_supports_task_budgets') is True
    assert profile.get('anthropic_supports_dynamic_filtering') is True
    assert profile.get('anthropic_default_code_execution_tool_version') == '20260120'

    # Sonnet-5-specific: forcing is allowed (unlike Fable/Mythos), fast speed is not (Opus-only)
    assert profile.get('supports_forced_tool_choice') is True
    assert profile.get('anthropic_supports_fast_speed') is False


def test_model_profile_opus_5():
    """Claude Opus 5 carries Opus 4.8's capability surface, with one deliberate divergence.

    Every flag below was verified live against the Anthropic API by probing `claude-opus-5`
    side by side with `claude-opus-4-8`: it accepts adaptive thinking, `low`/`medium`/`high`/
    `xhigh` effort, task budgets, json-schema output, forced `tool_choice`, tool search, the
    advisor tool, code execution `20260120`, and web search/fetch `20260209`; it rejects
    budget-based thinking and sampling settings. Unlike Sonnet 5 it also supports
    `anthropic_speed='fast'` (the API returns a fast-mode quota error rather than the
    `does not support the 'speed' parameter` 400 that unsupported models return).

    The divergence from 4.8 is `anthropic_disallows_top_effort_when_thinking_disabled`: Opus 5
    returns a 400 for `xhigh`/`max` effort while thinking is disabled, where 4.8 accepts it.
    """
    profile = anthropic_model_profile('claude-opus-5')
    assert profile == snapshot(
        {
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'thinking_tags': ('<thinking>', '</thinking>'),
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'supports_json_schema_output': True,
            'anthropic_supports_fast_speed': True,
            'supports_thinking': True,
            'thinking_always_enabled': False,
            'thinking_enabled_by_default': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_supports_adaptive_thinking': True,
            'anthropic_supports_effort': True,
            'anthropic_supports_dynamic_filtering': True,
            'anthropic_supports_xhigh_effort': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_budget_thinking': True,
            'anthropic_disallows_sampling_settings': True,
            'anthropic_disallows_temperature_with_top_p': False,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_disallows_top_effort_when_thinking_disabled': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'anthropic_supports_task_budgets': True,
            'supports_forced_tool_choice': True,
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 128000,
            'anthropic_max_strict_optional_parameters': 24,
            'anthropic_max_strict_tools': 20,
            'anthropic_max_strict_union_parameters': 16,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'tool_deferral_mode': 'standalone',
            'supported_native_tools': frozenset(
                {AdvisorTool, CodeExecutionTool, MCPServerTool, MemoryTool, ToolSearchTool, WebFetchTool, WebSearchTool}
            ),
        }
    )

    # The one divergence from Opus 4.8, which accepts `xhigh`/`max` with thinking disabled
    opus_4_8 = anthropic_model_profile('claude-opus-4-8')
    assert opus_4_8 is not None
    assert opus_4_8.get('anthropic_disallows_top_effort_when_thinking_disabled') is not True


def test_model_profile_opus_5_5():
    """Claude Opus 5.5 carries Opus 5's capability surface plus Fable 5.1's two breaking changes.

    Verified live against the Anthropic API by probing `claude-opus-5-5` side by side with
    `claude-opus-5`: both reject sampling settings and budget-based thinking, and both accept adaptive
    thinking, `low`/`xhigh`/`max` effort, task budgets, json-schema output, strict tools, tool search,
    the advisor tool, code execution `20260120`, web search/fetch `20260209`, a mid-conversation
    `system` entry, and `tool_addition` by reference. Both return the same fast-mode quota error for
    `anthropic_speed='fast'`, and Anthropic documents fast mode for Opus 5.5.

    Where Opus 5.5 diverges from Opus 5, it matches Fable 5.1: it returns a 400 for a forced
    `tool_choice` and for a thinking block replayed after the `system` prompt changes (with an explicit
    `prefix_mismatch_behavior` of `'error'`). It also rejects `thinking: {'type': 'disabled'}` at every
    effort level, so thinking can't be turned off and the `xhigh`/`max`-specific guard Opus 5 carries
    doesn't apply.
    """
    profile = anthropic_model_profile('claude-opus-5-5')
    opus_5 = anthropic_model_profile('claude-opus-5')
    assert profile is not None
    assert opus_5 is not None
    assert profile == {
        **opus_5,
        'thinking_always_enabled': True,
        'anthropic_disallows_top_effort_when_thinking_disabled': False,
        'supports_forced_tool_choice': False,
        'anthropic_binds_thinking_blocks': True,
    }


def test_model_profile_sonnet_5_5():
    """Claude Sonnet 5.5 carries Sonnet 5's capability surface plus the forcing and binding changes.

    Verified live against the Anthropic API by probing `claude-sonnet-5-5` side by side with
    `claude-sonnet-5`: both reject sampling settings, budget-based thinking, and fast mode, and both
    accept adaptive thinking at `xhigh` effort, task budgets, and json-schema output.

    Where Sonnet 5.5 diverges, it matches Opus 5.5: it returns a 400 for a forced `tool_choice` and for a
    thinking block replayed after the `system` prompt changes (with an explicit
    `prefix_mismatch_behavior` of `'error'`). It also rejects `thinking: {'type': 'disabled'}` in favor of
    `{'type': 'between_tools'}`, which turns thinking off and, like disabled thinking on Opus 5, returns a 400 for
    `xhigh` and `max` effort; live on the Anthropic API and on Bedrock. It also gets the sealed `<system>` rendering,
    which measured better than the native role.
    """
    profile = anthropic_model_profile('claude-sonnet-5-5')
    sonnet_5 = anthropic_model_profile('claude-sonnet-5')
    assert profile is not None
    assert sonnet_5 is not None
    assert profile == {
        **sonnet_5,
        'supports_forced_tool_choice': False,
        'anthropic_binds_thinking_blocks': True,
        'anthropic_disallows_top_effort_when_thinking_disabled': True,
        'anthropic_disables_thinking_with_between_tools': True,
        'needs_sealed_system_blocks': True,
    }


def test_model_profile_opus_5_6():
    """Claude Opus 5.6 carries Opus 5's capability surface plus the forcing, binding, and always-on changes.

    Verified live against the Anthropic API by probing `claude-opus-5-6` side by side with `claude-opus-5` and
    `claude-opus-5-5`: both 5.6 models reject sampling settings, budget-based thinking, `disabled` and
    `between_tools` thinking, and a forced `tool_choice`, and both accept adaptive thinking at every effort
    level (`low` to `max`), task budgets, json-schema output, strict tools, tool search, the advisor tool,
    code execution `20260120`, and web search `20260209`. Opus 5.6 rejects `speed: 'fast'` on the Claude API
    where Opus 5.5 accepts it, and the Gateway relays the same rejection (both verified live), so the shared
    profile excludes fast mode for it; Anthropic documents fast mode for Opus 5.6 on Claude Models on Google
    Cloud first, where the Google Cloud client opts it back in (see `test_opus_5_6_fast_speed_by_client_kind`).
    Both bind thinking blocks on every account: a replay after the `system`
    prompt changes returns a 400 with the behavior unset and explicit, and the `drop_block` retry shape
    (`adaptive` plus `block_binding`) drops the block.

    [What's new in Claude Opus 5.6](https://platform.claude.com/docs/en/models/opus-5-6/whats-new-opus-5-6) and
    its [migration guide](https://platform.claude.com/docs/en/models/opus-5-6/migration-guide).
    """
    profile = anthropic_model_profile('claude-opus-5-6')
    opus_5 = anthropic_model_profile('claude-opus-5')
    assert profile is not None
    assert opus_5 is not None
    assert profile == {
        **opus_5,
        'thinking_always_enabled': True,
        'anthropic_disallows_top_effort_when_thinking_disabled': False,
        'supports_forced_tool_choice': False,
        'anthropic_binds_thinking_blocks': True,
        'anthropic_supports_fast_speed': False,
    }


def test_model_profile_sonnet_5_6():
    """Claude Sonnet 5.6 carries Sonnet 5's capability surface plus the forcing, binding, and always-on changes.

    Verified live against the Anthropic API by probing `claude-sonnet-5-6` side by side with `claude-sonnet-5`
    and `claude-sonnet-5-5`: Sonnet 5.6 rejects sampling settings, budget-based thinking, `disabled` and
    `between_tools` thinking (Sonnet 5.5's way to turn thinking off), `speed: 'fast'`, and a forced
    `tool_choice`, and it accepts adaptive thinking at every effort level, task budgets, and json-schema
    output. Unlike Sonnet 5.5, it honours a native mid-conversation `system` entry (6 of 6 live runs against
    an opposing top-level instruction, where Sonnet 5 and 5.5 honoured it on none), so it keeps Sonnet 5's
    unsealed rendering. Both 5.6 models bind thinking blocks on every account, like Opus 5.6.

    [What's new in Claude Sonnet 5.6](https://platform.claude.com/docs/en/models/sonnet-5-6/whats-new-sonnet-5-6) and
    its [migration guide](https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide).
    """
    profile = anthropic_model_profile('claude-sonnet-5-6')
    sonnet_5 = anthropic_model_profile('claude-sonnet-5')
    assert profile is not None
    assert sonnet_5 is not None
    assert profile == {
        **sonnet_5,
        'thinking_always_enabled': True,
        'supports_forced_tool_choice': False,
        'anthropic_binds_thinking_blocks': True,
    }


def test_opus_5_6_fast_speed_by_client_kind():
    """Fast mode for Claude Opus 5.6 is off in the shared profile and on only for the Google Cloud client.

    The Claude API rejects `speed: 'fast'` on Opus 5.6 (400, verified live), and the Pydantic AI Gateway
    relays the same rejection (verified live; Opus 5.5 through the Gateway still accepts fast mode), so
    `anthropic_model_profile` excludes `claude-opus-5-6` from the `claude-opus-5` prefix. Anthropic
    documents fast mode for Opus 5.6 on Claude Models on Google Cloud first, so the Google Cloud client
    opts it back in; Bedrock (both transports) and OpenRouter surfaces read the shared profile's `False`.
    """
    pytest.importorskip('openai')
    pytest.importorskip('boto3')
    from pydantic_ai.providers.bedrock import BedrockProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    shared = anthropic_model_profile('claude-opus-5-6')
    assert shared is not None
    assert shared.get('anthropic_supports_fast_speed') is False

    direct = AnthropicModel('claude-opus-5-6', provider=AnthropicProvider(api_key='test'))
    assert direct.profile.get('anthropic_supports_fast_speed') is False
    direct_5_5 = AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key='test'))
    assert direct_5_5.profile.get('anthropic_supports_fast_speed') is True

    # Explicit stub credentials, so constructing the client never falls back to ADC / the metadata server.
    from google.auth.credentials import Credentials

    class _StubCredentials(Credentials):
        token = 'test-token'

        @property
        def expired(self) -> Literal[False]:  # pragma: no cover
            return False

        def refresh(self, request: Any) -> None: ...  # pragma: no cover

    google_cloud = AnthropicModel(
        'claude-opus-5-6',
        provider=AnthropicProvider(
            anthropic_client=AsyncAnthropicGoogleCloud(
                project='test-project', location='us-east5', workspace_id='ws-test', credentials=_StubCredentials()
            )
        ),
    )
    assert google_cloud.profile.get('anthropic_supports_fast_speed') is True

    bedrock_messages = AnthropicModel(
        'global.anthropic.claude-opus-5-6',
        provider=AnthropicProvider(anthropic_client=AsyncAnthropicBedrock(api_key='test', aws_region='us-east-1')),
    )
    assert bedrock_messages.profile.get('anthropic_supports_fast_speed') is False

    bedrock_converse = BedrockProvider(api_key='test', region_name='us-east-1').model_profile(
        'global.anthropic.claude-opus-5-6'
    )
    assert bedrock_converse is not None
    assert bedrock_converse.get('anthropic_supports_fast_speed') is False

    gateway = AnthropicModel(
        'claude-opus-5-6',
        provider=gateway_provider('anthropic', api_key='x', base_url='https://gateway.example.com/proxy'),
    )
    assert gateway.profile.get('anthropic_supports_fast_speed') is False

    openrouter = OpenRouterProvider(api_key='api-key').model_profile('anthropic/claude-opus-5.6')
    assert openrouter is not None
    assert openrouter.get('anthropic_supports_fast_speed') is False


def test_model_profile_haiku_5_5():
    """Haiku 5.5 uses Opus 5's existing defaults with two model-specific overrides.

    Anthropic documents Haiku 5.5's 128K output, adaptive default, `xhigh`/`max`, manual budget-thinking and
    non-default sampling rejection, disabled-thinking effort cap, task-budget support, and prefix binding. Fast mode
    docs list only Opus models; web-search docs cover dynamic filtering on Claude 4.6 and later. Live probes confirmed
    adaptive `xhigh`/`max` returned signed thinking blocks; adaptive default with no `thinking` setting and effort `high`
    also returned signed thinking blocks and positive thinking-token usage. Other live probes confirmed forced tool
    choice, task-budget acceptance, `code_execution_20260120`, BM25 search, Advisor, web-search request acceptance,
    deferred tool addition, inline system messages, and the `drop_block` transformation after a prefix change. The only
    Haiku-specific profile overrides are fast speed disabled, thinking-block binding enabled, a text block
    before a `system` entry that follows a tool result (for an application that opts into the native role), and the
    sealed `<system>` rendering, which measured better than the native role; unchanged fields retain Opus 5's existing profile defaults. See Anthropic's
    [overview](https://platform.claude.com/docs/en/models/haiku-5-5/overview),
    [mid-conversation system messages](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#placement-after-tool-results),
    [migration guide](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide),
    [thinking configuration](https://platform.claude.com/docs/en/build-with-claude/thinking-troubleshooting),
    [effort](https://platform.claude.com/docs/en/build-with-claude/effort),
    [task-budget support](https://platform.claude.com/docs/en/build-with-claude/task-budgets),
    [fast mode](https://platform.claude.com/docs/en/build-with-claude/fast-mode), and
    [web search and dynamic filtering](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool).
    """
    profile = anthropic_model_profile('claude-haiku-5-5')
    opus_5 = anthropic_model_profile('claude-opus-5')
    assert profile is not None
    assert opus_5 is not None
    assert profile == {
        **opus_5,
        'anthropic_supports_fast_speed': False,
        'anthropic_binds_thinking_blocks': True,
        'anthropic_distrusts_system_after_tool_result': True,
        'needs_sealed_system_blocks': True,
    }


@pytest.mark.parametrize(
    ('model_name', 'expected'),
    [('claude-sonnet-4-5', 'standalone'), ('claude-opus-4-1-20250805', None)],
)
def test_anthropic_tool_deferral_mode_tracks_tool_search_support(model_name: str, expected: str | None) -> None:
    """Shared profiles preserve standalone deferral for Claude 4.5+ across providers."""
    profile = anthropic_model_profile(model_name)
    assert profile is not None
    assert profile.get('tool_deferral_mode') == expected


@pytest.mark.parametrize(
    ('model_name', 'sealed'),
    [
        ('claude-sonnet-4-6', True),
        ('claude-haiku-5-5', True),
        ('claude-sonnet-4-5', False),
        ('claude-sonnet-5', False),
        ('claude-sonnet-5-5', True),
        ('claude-sonnet-5-6', False),
        ('claude-opus-5-6', False),
        ('claude-opus-5', False),
        ('claude-haiku-4-5', False),
    ],
)
def test_anthropic_sealed_system_block_models(model_name: str, sealed: bool):
    """A sealed model never gets the native role: its blocks are the `<system>` fallback."""
    profile = AnthropicModel(model_name, provider=AnthropicProvider(api_key='mock-api-key')).profile
    assert profile.get('needs_sealed_system_blocks', False) is sealed
    if sealed:
        assert profile.get('supports_inline_system_prompts') is False
        # Sonnet 4.6 rejects the entry; the other two take it, with the sealed block inside.
        assert profile.get('supports_request_scoped_system_prompts') is (model_name != 'claude-sonnet-4-6')

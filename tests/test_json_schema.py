"""Tests for the _json_schema module."""

from __future__ import annotations as _annotations

import json
import re
import sys
from collections.abc import Container
from copy import deepcopy
from itertools import islice, product
from typing import Annotated, Any, Literal

import pytest
from dirty_equals import IsPartialDict
from jsonschema.validators import validator_for
from pydantic import BaseModel, Field, create_model
from typing_extensions import TypeAliasType

from pydantic_ai import Agent, ModelMessage, ModelResponse, PromptedOutput, TextPart, Tool, UserError
from pydantic_ai._json_schema import (
    InlineDefsJsonSchemaTransformer,
    JsonSchema,
    JsonSchemaTransformer,
    definition_key,
    resolve_json_pointer,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer, GoogleOpenAPISchemaTransformer
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer

from ._inline_snapshot import snapshot
from .conftest import RequestCapture, try_import

with try_import() as provider_imports_successful:
    import httpx2
    from openai import AsyncOpenAI

    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.anthropic import AnthropicJsonSchemaTransformer
    from pydantic_ai.providers.bedrock import BedrockJsonSchemaTransformer, BedrockProvider
    from pydantic_ai.providers.openrouter import (
        OpenRouterProvider,
        _OpenRouterGoogleJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )

Key = TypeAliasType('Key', str)


class _PassthroughTransformer(JsonSchemaTransformer):
    def transform(self, schema: dict[str, Any]) -> dict[str, Any]:
        return schema


def test_simplify_nullable_unions():
    """Test the simplify_nullable_unions feature (deprecated, to be removed in v2)."""

    # Test with simplify_nullable_unions=True
    schema_with_null = {
        'anyOf': [
            {'type': 'string'},
            {'type': 'null'},
        ]
    }
    transformer = _PassthroughTransformer(schema_with_null, simplify_nullable_unions=True)
    result = transformer.walk()

    # Should collapse to a single nullable string
    assert result == {'type': 'string', 'nullable': True}

    # Test with simplify_nullable_unions=False (default)
    transformer2 = _PassthroughTransformer(schema_with_null, simplify_nullable_unions=False)
    result2 = transformer2.walk()

    # Should keep the anyOf structure
    assert 'anyOf' in result2
    assert len(result2['anyOf']) == 2

    # Test that non-nullable unions are unaffected
    schema_no_null = {
        'anyOf': [
            {'type': 'string'},
            {'type': 'number'},
        ]
    }
    transformer3 = _PassthroughTransformer(schema_no_null, simplify_nullable_unions=True)
    result3 = transformer3.walk()

    # Should keep anyOf since it's not nullable
    assert 'anyOf' in result3
    assert len(result3['anyOf']) == 2


def test_schema_defs_not_modified():
    """Test that the original schema $defs are not modified during transformation."""

    # Create a schema with $defs that should not be modified
    original_schema = {
        'type': 'object',
        'properties': {'value': {'$ref': '#/$defs/TestUnion'}},
        '$defs': {
            'TestUnion': {
                'anyOf': [
                    {'type': 'string'},
                    {'type': 'number'},
                ],
                'title': 'TestUnion',
            }
        },
    }

    # Keep a deepcopy to compare against later
    original_schema_copy = deepcopy(original_schema)

    # Transform the schema
    transformer = _PassthroughTransformer(original_schema)
    result = transformer.walk()

    # Verify the original schema was not modified
    assert original_schema == original_schema_copy

    # Verify the result is correct
    assert result == original_schema_copy


@pytest.mark.parametrize('value_schema', [True, False])
def test_boolean_schema_nodes_round_trip(value_schema: bool):
    """Boolean JSON Schema nodes should not crash the walker."""

    original_schema = {
        'type': 'object',
        'properties': {
            'fields': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'value': value_schema,
                    },
                },
            }
        },
    }

    transformer = _PassthroughTransformer(original_schema)

    assert transformer.walk() == original_schema


_MALFORMED_SCHEMAS: dict[str, tuple[Any, str]] = {
    # id: (schema, expected error message)
    'propertyNames-is-a-string': (
        {'type': 'object', 'propertyNames': 'x'},
        "Invalid JSON Schema at `propertyNames`: a schema must be an object or a boolean, got 'x'",
    ),
    'contains-is-a-string': (
        {'type': 'array', 'contains': 'x'},
        "Invalid JSON Schema at `contains`: a schema must be an object or a boolean, got 'x'",
    ),
    'root-is-a-string': (
        'string',
        "Invalid JSON Schema at `<root>`: a schema must be an object or a boolean, got 'string'",
    ),
    'subschema-is-a-string': (
        {'type': 'object', 'properties': {'x': 'string'}},
        "Invalid JSON Schema at `properties.x`: a schema must be an object or a boolean, got 'string'",
    ),
    'subschema-is-a-list': (
        {'type': 'object', 'properties': {'x': ['string']}},
        "Invalid JSON Schema at `properties.x`: a schema must be an object or a boolean, got ['string']",
    ),
    'nested': (
        {'type': 'object', 'properties': {'x': {'type': 'object', 'properties': {'y': 'string'}}}},
        "Invalid JSON Schema at `properties.x.properties.y`: a schema must be an object or a boolean, got 'string'",
    ),
    'properties-is-a-string': (
        {'type': 'object', 'properties': 'nope'},
        "Invalid JSON Schema at `properties`: `properties` must be an object of schemas, got 'nope'",
    ),
    'properties-is-empty-string': (
        {'type': 'object', 'properties': ''},
        "Invalid JSON Schema at `properties`: `properties` must be an object of schemas, got ''",
    ),
    'patternProperties-is-a-string': (
        {'type': 'object', 'patternProperties': 'nope'},
        "Invalid JSON Schema at `patternProperties`: `patternProperties` must be an object of schemas, got 'nope'",
    ),
    'additionalProperties-is-a-string': (
        {'type': 'object', 'additionalProperties': 'nope'},
        "Invalid JSON Schema at `additionalProperties`: a schema must be an object or a boolean, got 'nope'",
    ),
    'items-is-zero': (
        {'type': 'array', 'items': 0},
        'Invalid JSON Schema at `items`: a schema must be an object or a boolean, got 0',
    ),
    # A list `items` is draft 4 tuple validation, so it's checked member by member.
    'items-list-member-is-a-string': (
        {'type': 'array', 'items': ['string']},
        "Invalid JSON Schema at `items.0`: a schema must be an object or a boolean, got 'string'",
    ),
    'prefixItems-is-a-string': (
        {'type': 'array', 'prefixItems': 'nope'},
        "Invalid JSON Schema at `prefixItems`: `prefixItems` must be a list of schemas, got 'nope'",
    ),
    'anyOf-is-a-string': (
        {'anyOf': 'nope'},
        "Invalid JSON Schema at `anyOf`: `anyOf` must be a list of schemas, got 'nope'",
    ),
    'anyOf-member-is-a-string': (
        {'anyOf': [{'type': 'string'}, 'nope']},
        "Invalid JSON Schema at `anyOf.1`: a schema must be an object or a boolean, got 'nope'",
    ),
    'allOf-is-a-string-typed': (
        {'type': 'object', 'allOf': 'nope'},
        "Invalid JSON Schema at `allOf`: `allOf` must be a list of schemas, got 'nope'",
    ),
    'defs-is-a-string': (
        {'type': 'object', '$defs': 'nope'},
        "Invalid JSON Schema at `$defs`: `$defs` must be an object of schemas, got 'nope'",
    ),
    'defs-entry-is-a-string': (
        {'type': 'object', 'properties': {'x': {'$ref': '#/$defs/X'}}, '$defs': {'X': 'nope'}},
        "Invalid JSON Schema at `$defs.X`: a schema must be an object or a boolean, got 'nope'",
    ),
    'ref-is-an-int': (
        {'type': 'object', 'properties': {'x': {'$ref': 5}}},
        'Invalid JSON Schema at `properties.x.$ref`: `$ref` must be a string, got 5',
    ),
    'type-is-an-int': (
        {'type': 5},
        'Invalid JSON Schema at `type`: `type` must be a string or a list of strings, got 5',
    ),
    'required-is-an-int': (
        {'type': 'object', 'required': 5},
        'Invalid JSON Schema at `required`: `required` must be a list, got 5',
    ),
    'enum-is-an-int': (
        {'type': 'object', 'properties': {'x': {'enum': 5}}},
        'Invalid JSON Schema at `properties.x.enum`: `enum` must be a list, got 5',
    ),
    'type-list-has-an-int': (
        {'type': ['string', 5]},
        "Invalid JSON Schema at `type`: `type` must be a string or a list of strings, got ['string', 5]",
    ),
    'minItems-is-a-string': (
        {'type': 'array', 'items': {'type': 'string'}, 'minItems': 'x'},
        "Invalid JSON Schema at `minItems`: `minItems` must be an integer, got 'x'",
    ),
    'minItems-is-a-bool': (
        {'type': 'array', 'items': {'type': 'string'}, 'minItems': True},
        'Invalid JSON Schema at `minItems`: `minItems` must be an integer, got True',
    ),
    'minItems-is-a-fraction': (
        {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1.5},
        'Invalid JSON Schema at `minItems`: `minItems` must be an integer, got 1.5',
    ),
    'defs-entry-union-member-is-a-string': (
        {'type': 'object', '$defs': {'X': {'anyOf': [{'type': 'string'}, 'nope']}}},
        "Invalid JSON Schema at `$defs.X.anyOf.1`: a schema must be an object or a boolean, got 'nope'",
    ),
}


@pytest.mark.parametrize('transformer_cls', [_PassthroughTransformer, InlineDefsJsonSchemaTransformer])
@pytest.mark.parametrize('case', list(_MALFORMED_SCHEMAS), ids=list(_MALFORMED_SCHEMAS))
def test_malformed_schema_raises_user_error(transformer_cls: type[JsonSchemaTransformer], case: str):
    """A schema whose shape is not that of a JSON Schema is rejected when the transformer is constructed.

    Draft 2020-12, section 4.3: a schema is an object or a boolean. Such shapes only come from hand-written
    or third-party (e.g. MCP) tool definitions, which are passed through as plain dicts. The transformers used
    to crash on them with an `AttributeError`/`TypeError` from wherever the keyword happened to be read, and
    falsy values slipped through to the provider; instead the keywords the transformers read are declared
    once and checked once, and the error names the offending node.

    Unit test rather than VCR: the check fires before a request exists, so there is nothing to record.
    """
    schema, message = _MALFORMED_SCHEMAS[case]

    with pytest.raises(UserError) as exc_info:
        transformer_cls(deepcopy(schema))

    assert str(exc_info.value) == message


def test_malformed_schema_reached_through_a_json_pointer_raises_user_error():
    """An inlining walker follows a `$ref` into draft-07 `definitions`, which the up-front check doesn't visit."""
    schema = {
        'type': 'object',
        'properties': {'a': {'$ref': '#/definitions/A'}},
        'definitions': {'A': {'type': 'object', 'properties': {'b': 'string'}}},
    }

    with pytest.raises(UserError) as exc_info:
        InlineDefsJsonSchemaTransformer(schema).walk()

    assert str(exc_info.value) == (
        "Invalid JSON Schema at `definitions.A.properties.b`: a schema must be an object or a boolean, got 'string'"
    )


def test_schema_shape_ignores_keywords_the_transformers_do_not_read():
    """Provider extensions and keywords outside the declared shape pass through untouched, whatever their values."""
    schema = {
        'type': 'object',
        'properties': {'x': {'type': 'string', 'format': 5, 'nullable': 'yes', 'x-custom': {'a': 1}}},
        'discriminator': 'not-an-object',
        'not': 'not-checked',
    }

    assert _PassthroughTransformer(deepcopy(schema)).walk() == schema


@pytest.mark.skipif(not provider_imports_successful(), reason='provider packages not installed')
@pytest.mark.parametrize('strict', [None, True, False])
def test_malformed_schema_error_is_the_same_for_every_provider(strict: bool | None):
    """The check runs before any provider `transform()`, so the error does not depend on the model in use.

    On `main` the same input crashed at different points, or not at all, depending on the transformer.
    """
    schema = {'type': 'object', 'properties': {'x': 'string'}}
    message = "Invalid JSON Schema at `properties.x`: a schema must be an object or a boolean, got 'string'"

    for transformer_cls in (
        OpenAIJsonSchemaTransformer,
        GoogleJsonSchemaTransformer,
        GoogleOpenAPISchemaTransformer,
        AnthropicJsonSchemaTransformer,
        BedrockJsonSchemaTransformer,
        _OpenRouterGoogleJsonSchemaTransformer,
    ):
        with pytest.raises(UserError) as exc_info:
            transformer_cls(deepcopy(schema), strict=strict)
        assert str(exc_info.value) == message, transformer_cls.__name__


_VALID_SCHEMAS: dict[str, Any] = {
    'type-is-a-list': {'type': ['string', 'null']},
    # Tuples serialize as JSON arrays, and worked before the shape check existed.
    'type-is-a-tuple': {'type': ('string', 'null')},
    'required-is-a-tuple': {'type': 'object', 'properties': {'a': {'type': 'string'}}, 'required': ('a',)},
    'enum-is-a-tuple': {'enum': ('a', 'b')},
    'anyOf-is-a-tuple': {'anyOf': ({'type': 'string'}, {'type': 'null'})},
    'prefixItems-is-a-tuple': {'type': 'array', 'prefixItems': ({'type': 'string'},)},
    # Since draft 6, a number with a zero fractional part is an integer.
    'minItems-is-an-integral-float': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 2.0},
    # `None` is treated as an absent key, as tooling that dumps with `exclude_none=False` produces.
    'none-subschemas': {'additionalProperties': None, 'items': None, 'propertyNames': None, 'contains': None},
    'boolean-property': {'type': 'object', 'properties': {'x': True, 'y': False}},
    'boolean-pattern-property': {'type': 'object', 'patternProperties': {'^x': True}},
    'boolean-additional-properties': {'type': 'object', 'additionalProperties': False},
    'boolean-items': {'type': 'array', 'items': True},
    'boolean-property-names': {'type': 'object', 'propertyNames': True},
    'boolean-contains': {'type': 'array', 'contains': True},
    'boolean-prefix-item': {'type': 'array', 'prefixItems': [True, {'type': 'string'}]},
    'boolean-union-member': {'anyOf': [{'type': 'string'}, False]},
    'empty-containers': {'type': 'object', 'properties': {}, 'required': [], 'allOf': [], 'enum': []},
    'min-items-zero': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 0},
}


@pytest.mark.parametrize('case', list(_VALID_SCHEMAS), ids=list(_VALID_SCHEMAS))
def test_schema_shape_accepts_valid_schemas(case: str):
    """Shapes JSON Schema allows and the walker already handles must not be rejected by the check."""
    schema = _VALID_SCHEMAS[case]

    # Compared as JSON, since the walker rebuilds a tuple of schemas as a list.
    assert json.loads(json.dumps(_PassthroughTransformer(deepcopy(schema)).walk())) == json.loads(json.dumps(schema))


def test_schema_shape_accepts_a_boolean_defs_entry():
    """A boolean `$defs` entry is a valid schema, so the check passes it.

    The inlining walker still crashes on it (issue #8621); that is a library bug on a valid schema, and the
    shape check must not turn it into a "your schema is invalid" error.
    """
    _PassthroughTransformer({'type': 'object', '$defs': {'X': True}})


def test_boolean_schema_in_single_member_union():
    """A union that collapses to a single boolean member should be preserved."""

    schema = {'anyOf': [True]}
    result = _PassthroughTransformer(schema).walk()
    assert result == {'anyOf': [True]}


def test_simplify_nullable_union_with_boolean_member():
    """simplify_nullable_unions should not crash when a member is a boolean schema."""

    schema = {'anyOf': [True, {'type': 'null'}]}
    result = _PassthroughTransformer(schema, simplify_nullable_unions=True).walk()
    assert result == {'anyOf': [True, {'type': 'null'}]}


def test_allof_members_are_recursed():
    """allOf composition members should be recursed into by the walker, like anyOf/oneOf.

    This is a unit test because the walker is an internal helper and the regression is
    about its recursion shape, not a provider payload a VCR cassette would catch.
    """

    visited: list[dict[str, Any]] = []

    class _VisitingTransformer(JsonSchemaTransformer):
        def transform(self, schema: dict[str, Any]) -> dict[str, Any]:
            if 'type' in schema and schema.get('type') == 'object':
                visited.append(schema)
            return schema

    schema = {
        'allOf': [
            {'type': 'object', 'properties': {'a': {'type': 'string'}}},
            {'type': 'object', 'properties': {'b': {'type': 'integer'}}},
        ],
    }

    result = _VisitingTransformer(deepcopy(schema)).walk()

    # Both allOf members were recursed into (their object subschemas were visited).
    assert visited == [
        {'type': 'object', 'properties': {'a': {'type': 'string'}}},
        {'type': 'object', 'properties': {'b': {'type': 'integer'}}},
    ]

    # The allOf structure is preserved with transformed members.
    assert result == {
        'allOf': [
            {'type': 'object', 'properties': {'a': {'type': 'string'}}},
            {'type': 'object', 'properties': {'b': {'type': 'integer'}}},
        ],
    }


def test_allof_with_refs_is_inlined():
    """InlineDefsJsonSchemaTransformer should inline $ref members inside allOf.

    Before the fix, allOf members were never recursed into, so $ref resolution and
    inlining were bypassed for them. This is a unit test pinning the internal walk
    shape because the schema transformer is an internal helper used by providers.
    """

    from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer

    schema = {
        'allOf': [
            {'$ref': '#/$defs/Foo'},
            {'type': 'object', 'properties': {'b': {'type': 'integer'}}},
        ],
        '$defs': {
            'Foo': {'type': 'object', 'properties': {'a': {'type': 'string'}}},
        },
    }

    result = InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()

    # The $ref inside allOf was inlined; no $defs should remain since there are no
    # recursive refs and inlining is preferred.
    assert '$defs' not in result
    assert 'allOf' in result
    assert result['allOf'][0] == {'type': 'object', 'properties': {'a': {'type': 'string'}}}
    assert result['allOf'][1] == {'type': 'object', 'properties': {'b': {'type': 'integer'}}}


def test_typed_schema_anyof_member_is_recursed_google():
    """GoogleJsonSchemaTransformer should strip unsupported keys from anyOf members of a typed node.

    Before the fix, composition members (allOf/anyOf/oneOf) were only recursed when the node
    had no `type`. A typed node (e.g. `type: object`) with a sibling `anyOf` left its
    members untransformed, so provider-specific cleanup (Google strips `title` and
    `exclusiveMinimum`) was never applied to them.
    """
    from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer

    schema = {
        'type': 'object',
        'properties': {'p': {'type': 'string'}},
        'anyOf': [{'type': 'integer', 'title': 'Count', 'exclusiveMinimum': 0}],
    }

    result = GoogleJsonSchemaTransformer(deepcopy(schema)).walk()

    member = result['anyOf'][0]
    assert member['type'] == 'integer'
    assert 'title' not in member
    assert 'exclusiveMinimum' not in member


def test_typed_schema_anyof_member_is_recursed_openai_strict():
    """OpenAIJsonSchemaTransformer strict should add strict fields to anyOf members of a typed node.

    Before the fix, composition members of a typed node were never walked, so OpenAI strict
    mode additions (`additionalProperties: false` and `required`) were missing from them.
    """
    schema = {
        'type': 'object',
        'properties': {'p': {'type': 'string'}},
        'anyOf': [{'type': 'object', 'properties': {'q': {'type': 'integer'}}}],
    }

    result = OpenAIJsonSchemaTransformer(deepcopy(schema), strict=True).walk()

    member = result['anyOf'][0]
    assert member['type'] == 'object'
    assert member['additionalProperties'] is False
    assert member['required'] == ['q']


def test_described_options_fold_into_one_enum_google():
    """An `Enum` with member docstrings renders as `anyOf` of described `const`s; Gemini gets one `enum` again.

    Gemini does not hold the model to an `anyOf` of one-value `enum`s the way it holds it to a plain `enum`,
    so the options fold back together and each description moves into the parent's.
    """
    from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer

    schema = {
        'type': 'string',
        'description': 'How urgent the ticket is.',
        'anyOf': [
            {'const': 'low', 'description': 'Can wait a week.'},
            {'const': 'high', 'description': 'Needs attention today.'},
            {'const': 'unknown'},
        ],
    }

    assert GoogleJsonSchemaTransformer(deepcopy(schema)).walk() == snapshot(
        {
            'type': 'string',
            'enum': ['low', 'high', 'unknown'],
            'description': 'How urgent the ticket is.\nlow: Can wait a week.\nhigh: Needs attention today.',
        }
    )
    # A union of real alternatives is left alone, and so is one of single values of different types.
    mixed = {'anyOf': [{'const': 'low'}, {'type': 'integer'}]}
    assert GoogleJsonSchemaTransformer(deepcopy(mixed)).walk() == snapshot(
        {'anyOf': [{'enum': ['low'], 'type': 'string'}, {'type': 'integer'}]}
    )
    typed_apart = {'anyOf': [{'const': 'low'}, {'const': 1}]}
    assert GoogleJsonSchemaTransformer(deepcopy(typed_apart)).walk() == snapshot(
        {'anyOf': [{'enum': ['low'], 'type': 'string'}, {'enum': [1], 'type': 'integer'}]}
    )
    # A parent with its own `enum`, or typed differently from its options, is left alone: folding would widen it.
    own_enum = {'type': 'string', 'enum': ['low'], 'anyOf': [{'const': 'low'}, {'const': 'high'}]}
    assert GoogleJsonSchemaTransformer(deepcopy(own_enum)).walk() == snapshot(
        {
            'type': 'string',
            'enum': ['low'],
            'anyOf': [{'enum': ['low'], 'type': 'string'}, {'enum': ['high'], 'type': 'string'}],
        }
    )
    typed_parent = {'type': 'string', 'anyOf': [{'const': 1}, {'const': 2}]}
    assert GoogleJsonSchemaTransformer(deepcopy(typed_parent)).walk() == snapshot(
        {'type': 'string', 'anyOf': [{'enum': [1], 'type': 'integer'}, {'enum': [2], 'type': 'integer'}]}
    )
    # Options with no descriptions and no type fold into a bare `enum`, with nothing added to the description.
    bare = {'anyOf': [{'enum': ['a']}, {'enum': ['b']}]}
    assert GoogleJsonSchemaTransformer(deepcopy(bare)).walk() == snapshot({'enum': ['a', 'b']})


def test_typeless_anyof_member_still_recursed():
    """Control: typeless anyOf members continue to be recursed via _handle_union."""
    from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer

    schema = {
        'anyOf': [{'type': 'integer', 'title': 'Count', 'exclusiveMinimum': 0}],
    }

    result = GoogleJsonSchemaTransformer(deepcopy(schema)).walk()

    # Single-member union collapses into the member, which is still transformed.
    assert result == {'type': 'integer'}


def test_list_form_items_are_walked():
    """A draft-7 tuple, spelled as an `items` list rather than `prefixItems`, has each of its schemas walked.

    `zod-to-json-schema`, which the MCP TypeScript SDK uses for zod v3 tool schemas, emits this shape.
    The walk runs before any request is built, so the transformer output is asserted directly.
    """
    schema = {
        '$defs': {'Point': {'title': 'Point', 'type': 'object', 'properties': {'x': {'type': 'integer'}}}},
        'type': 'object',
        'properties': {
            'pair': {'type': 'array', 'items': [{'type': 'string', 'title': 'A'}, {'$ref': '#/$defs/Point'}]}
        },
    }

    # OpenAI keeps `$defs` and strips `title` from each element.
    assert OpenAIJsonSchemaTransformer(deepcopy(schema), strict=False).walk() == snapshot(
        {
            'type': 'object',
            'properties': {'pair': {'type': 'array', 'items': [{'type': 'string'}, {'$ref': '#/$defs/Point'}]}},
            '$defs': {'Point': {'type': 'object', 'properties': {'x': {'type': 'integer'}}}},
        }
    )
    # Inlining resolves the `$ref` inside the list.
    assert InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk() == snapshot(
        {
            'type': 'object',
            'properties': {
                'pair': {
                    'type': 'array',
                    'items': [
                        {'type': 'string', 'title': 'A'},
                        {'title': 'Point', 'type': 'object', 'properties': {'x': {'type': 'integer'}}},
                    ],
                }
            },
        }
    )


def test_inline_defs_preserves_ref_sibling_keywords():
    """Test internal schema walking, which has no provider request to cover with VCR."""
    schema = {
        'type': 'object',
        'properties': {
            'field': {'$ref': '#/$defs/Foo', 'description': 'field-level description', 'default': None},
        },
        '$defs': {
            'Foo': {
                'type': 'object',
                'description': 'model-level description',
                'default': 'model default',
                'properties': {'x': {'type': 'integer'}},
            }
        },
    }

    result = InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()
    field = result['properties']['field']

    # The referenced definition is inlined...
    assert field['type'] == 'object'
    assert field['properties'] == {'x': {'type': 'integer'}}
    assert '$ref' not in field
    # ...and the sibling keywords are preserved rather than dropped.
    assert field['description'] == 'field-level description'
    assert field['default'] is None


# The schema pydantic emits for `Pet = TypeAliasType('Pet', Union[Cat, Dog])` used as two fields of one
# model: a union-typed `$def` referenced more than once.
SHARED_UNION_DEF_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'title': 'Args',
    'properties': {
        'first': {'$ref': '#/$defs/Pet'},
        'second': {'$ref': '#/$defs/Pet'},
    },
    'required': ['first', 'second'],
    '$defs': {
        'Cat': {
            'type': 'object',
            'title': 'Cat',
            'properties': {'meow': {'type': 'string', 'title': 'Meow'}},
            'required': ['meow'],
        },
        'Dog': {
            'type': 'object',
            'title': 'Dog',
            'properties': {'woof': {'type': 'string', 'title': 'Woof'}},
            'required': ['woof'],
        },
        'Pet': {'anyOf': [{'$ref': '#/$defs/Cat'}, {'$ref': '#/$defs/Dog'}]},
    },
}

INLINED_PET: dict[str, Any] = {
    'anyOf': [
        {
            'type': 'object',
            'title': 'Cat',
            'properties': {'meow': {'type': 'string', 'title': 'Meow'}},
            'required': ['meow'],
        },
        {
            'type': 'object',
            'title': 'Dog',
            'properties': {'woof': {'type': 'string', 'title': 'Woof'}},
            'required': ['woof'],
        },
    ]
}


def test_inline_defs_repeated_union_ref():
    """Every `$ref` to a union `$def` inlines the whole definition, not just the first one.

    The first inline site used to walk the stored definition in place and pop its `anyOf` off it, so
    every later `$ref` to the same definition inlined `{}` — a schema meaning "anything", silently
    sent to the model. Unit test: the corruption is in the walker itself, and a cassette would only
    pin one provider's copy of the resulting payload.
    """
    result = InlineDefsJsonSchemaTransformer(deepcopy(SHARED_UNION_DEF_SCHEMA)).walk()

    assert result['properties']['first'] == INLINED_PET
    assert result['properties']['second'] == INLINED_PET


def test_inlined_defs_are_independent_objects():
    """Each inline site gets its own objects, so mutating one doesn't reach through to the others.

    The missing copy that emptied union definitions also left object subtrees aliased across sites.
    """
    result = InlineDefsJsonSchemaTransformer(deepcopy(SHARED_UNION_DEF_SCHEMA)).walk()
    first = result['properties']['first']
    second = result['properties']['second']

    assert first is not second
    first['anyOf'][0]['properties']['meow']['type'] = 'integer'
    assert second['anyOf'][0]['properties']['meow']['type'] == 'string'


def test_inline_defs_does_not_mutate_defs():
    """Inlining reads the stored definitions without walking or transforming them in place."""
    schema = deepcopy(SHARED_UNION_DEF_SCHEMA)
    transformer = InlineDefsJsonSchemaTransformer(schema)
    transformer.walk()

    assert schema == SHARED_UNION_DEF_SCHEMA
    assert transformer.defs == SHARED_UNION_DEF_SCHEMA['$defs']


def test_inline_defs_walks_each_def_once():
    """A `$def` is walked once per `walk()`, however many times it's referenced.

    Inlining correctly means expanding the definition's whole subtree at every reference site, which
    without this would repeat the walk once per site (and, transitively, once per nested `$ref`).
    """
    transformed: list[str] = []

    class _TitleRecordingTransformer(InlineDefsJsonSchemaTransformer):
        def transform(self, schema: dict[str, Any]) -> dict[str, Any]:
            if title := schema.get('title'):
                transformed.append(title)
            return schema

    _TitleRecordingTransformer(deepcopy(SHARED_UNION_DEF_SCHEMA)).walk()

    # `Cat` and `Dog` are each walked once even though `Pet` — itself walked once for both fields —
    # references them, and each field inlines a copy of the result.
    assert transformed == ['Meow', 'Cat', 'Woof', 'Dog', 'Args']


def test_inline_defs_rewalks_defs_on_each_walk():
    """Each `walk()` transforms definitions using the transformer's current state."""

    class _StrictTitleTransformer(InlineDefsJsonSchemaTransformer):
        def transform(self, schema: dict[str, Any]) -> dict[str, Any]:
            if self.strict and (title := schema.get('title')):
                schema['title'] = title.upper()
            return schema

    schema = {
        'type': 'object',
        'properties': {'value': {'$ref': '#/$defs/Value'}},
        '$defs': {'Value': {'type': 'string', 'title': 'Value'}},
    }
    transformer = _StrictTitleTransformer(schema, strict=False)

    assert transformer.walk()['properties']['value']['title'] == 'Value'

    transformer.strict = True

    assert transformer.walk()['properties']['value']['title'] == 'VALUE'


def test_inline_defs_repeated_ref_with_siblings():
    """`$ref` sibling keywords apply to their own site only, never to the shared definition."""
    schema = {
        'type': 'object',
        'properties': {
            'described': {'$ref': '#/$defs/Pet', 'description': 'field-level description'},
            'plain': {'$ref': '#/$defs/Pet'},
            'defaulted': {'$ref': '#/$defs/Pet', 'default': None},
        },
        '$defs': {'Pet': {'anyOf': [{'type': 'string'}, {'type': 'integer'}]}},
    }

    result = InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()

    pet = {'anyOf': [{'type': 'string'}, {'type': 'integer'}]}
    assert result['properties']['described'] == {**pet, 'description': 'field-level description'}
    assert result['properties']['plain'] == pet
    assert result['properties']['defaulted'] == {**pet, 'default': None}


_VALUE_LIMIT = 1_000
"""The limit these tests patch in, so their schemas stay small."""


def _doubling_chain(levels: int) -> JsonSchema:
    """A schema whose definitions each refer to the one below twice, so inlining it doubles per level."""
    defs: dict[str, Any] = {'D0': {'type': 'string'}}
    for i in range(1, levels + 1):
        ref = {'$ref': f'#/$defs/D{i - 1}'}
        defs[f'D{i}'] = {'type': 'object', 'properties': {'a': ref, 'b': ref}}
    return {'type': 'object', 'properties': {'x': {'$ref': f'#/$defs/D{levels}'}}, '$defs': defs}


def test_inlining_past_the_value_limit_is_refused_before_the_request(monkeypatch: pytest.MonkeyPatch):
    """A tool schema that would only grow past the limit once inlined is refused while the request is prepared.

    `FunctionModel` rather than VCR: the profiles that inline `$defs` are served by many providers, and the limit is
    reached while preparing the request, before any provider is involved.
    """

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])  # pragma: no cover

    def look_up(**kwargs: Any) -> str:
        return 'found'  # pragma: no cover

    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', _VALUE_LIMIT, raising=False)
    # Over 2 ** levels JSON values once inlined, from a schema of a few dozen.
    schema = _doubling_chain(_VALUE_LIMIT.bit_length())
    tool = Tool.from_schema(look_up, name='look_up', description=None, json_schema=schema)
    agent = Agent(FunctionModel(model_function, profile=meta_model_profile('llama-3.3-70b')), tools=[tool])

    with pytest.raises(
        UserError, match=f"^The JSON schema of tool 'look_up' is too large: .* more than {_VALUE_LIMIT:,} JSON values"
    ):
        agent.run_sync('look it up')


def test_an_output_schema_past_the_value_limit_is_refused_before_the_request(monkeypatch: pytest.MonkeyPatch):
    """The schema a prompted output describes is limited the same way, and the error says it is the output's."""

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('{}')])  # pragma: no cover

    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', _VALUE_LIMIT, raising=False)
    # Each level refers to the one below twice, so inlining doubles per level.
    level: type[BaseModel] = create_model('Level0', a=(bool, ...), b=(bool, ...))
    for i in range(1, _VALUE_LIMIT.bit_length() + 1):
        level = create_model(f'Level{i}', a=(level, ...), b=(level, ...))
    agent = Agent(
        FunctionModel(model_function, profile=meta_model_profile('llama-3.3-70b')), output_type=PromptedOutput(level)
    )

    with pytest.raises(
        UserError, match=f'^The output JSON schema is too large: .* more than {_VALUE_LIMIT:,} JSON values'
    ):
        agent.run_sync('fill it in')


def test_inlining_counts_every_value_of_every_copy(monkeypatch: pytest.MonkeyPatch):
    """The count is what inlining adds: every value in a definition, at each site it is copied to, walked or not."""
    pet = {'type': 'object', 'properties': {'kind': {'enum': ['cat', 'dog']}}}
    schema = {
        'type': 'object',
        'properties': {name: {'$ref': '#/$defs/Pet'} for name in ('a', 'b', 'c')},
        '$defs': {'Pet': pet},
    }
    # Three copies of `Pet`, of 7 JSON values each: the object, its `type` and `properties`, and `kind` with its
    # `enum` list of two.
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', 21, raising=False)

    assert InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()['properties'] == {'a': pet, 'b': pet, 'c': pet}

    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', 20, raising=False)

    with pytest.raises(UserError, match='expand to more than 20 JSON values'):
        InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()


def test_a_schema_walked_without_inlining_is_not_limited(monkeypatch: pytest.MonkeyPatch):
    """Without inlining, each definition is walked once and a `$ref` stays a `$ref`, so nothing expands."""
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', _VALUE_LIMIT, raising=False)
    schema = _doubling_chain(_VALUE_LIMIT.bit_length())

    assert _PassthroughTransformer(deepcopy(schema)).walk() == schema


def test_inline_defs_skips_keywords_without_matching_type():
    """Object and array keywords are deliberately left as written, `$ref`s included, without a matching `type`.

    They're walked only when `type` is exactly `'object'` or `'array'` respectively. The dangling `$ref` is the
    documented output, not a bug: see the `InlineDefsJsonSchemaTransformer` docstring, and the comment in
    `JsonSchemaTransformer._handle` for why these keywords aren't walked. Setting `type` to `'object'` gets the
    reference inlined. Unit test: the behavior is the walker's own, and a cassette would only pin one provider's
    copy of the payload.
    """
    schema = {
        '$defs': {'Payload': {'type': 'object', 'properties': {'value': {'type': 'string'}}}},
        'properties': {'payload': {'$ref': '#/$defs/Payload'}},
    }

    assert InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk() == snapshot(
        {'properties': {'payload': {'$ref': '#/$defs/Payload'}}}
    )
    assert InlineDefsJsonSchemaTransformer({**deepcopy(schema), 'type': ['object', 'null']}).walk() == snapshot(
        {'properties': {'payload': {'$ref': '#/$defs/Payload'}}, 'type': ['object', 'null']}
    )
    assert InlineDefsJsonSchemaTransformer(
        {'$defs': deepcopy(schema['$defs']), 'items': {'$ref': '#/$defs/Payload'}}
    ).walk() == snapshot({'items': {'$ref': '#/$defs/Payload'}})
    assert InlineDefsJsonSchemaTransformer({**deepcopy(schema), 'type': 'object'}).walk() == snapshot(
        {'properties': {'payload': {'type': 'object', 'properties': {'value': {'type': 'string'}}}}, 'type': 'object'}
    )


def test_inline_defs_recursive_ref():
    """A recursive `$def` is emitted as `$defs` + `$ref`, walked and transformed like the rest.

    The definition emitted alongside the `$ref` used to be the object the walk had transformed in
    place; now that inlining copies instead, it comes from the same walked-once definition the inline
    sites are copied from. The transformer uppercases titles so a raw, unwalked definition would show.
    """

    class _TitleUpperTransformer(InlineDefsJsonSchemaTransformer):
        def transform(self, schema: dict[str, Any]) -> dict[str, Any]:
            if title := schema.get('title'):
                schema['title'] = title.upper()
            return schema

    schema = {
        'type': 'object',
        'title': 'Wrapper',
        'properties': {'a': {'$ref': '#/$defs/Node'}, 'b': {'$ref': '#/$defs/Node'}},
        '$defs': {
            'Node': {
                'type': 'object',
                'title': 'Node',
                'properties': {'children': {'type': 'array', 'title': 'Children', 'items': {'$ref': '#/$defs/Node'}}},
            }
        },
    }

    transformer = _TitleUpperTransformer(deepcopy(schema))
    result = transformer.walk()

    assert transformer.recursive_refs == {'Node'}
    walked_node = {
        'type': 'object',
        'title': 'NODE',
        'properties': {'children': {'type': 'array', 'title': 'CHILDREN', 'items': {'$ref': '#/$defs/Node'}}},
    }
    assert result == {
        '$defs': {
            'Node': walked_node,
            'Wrapper': {
                'type': 'object',
                'title': 'WRAPPER',
                # The first site unpacks one level of the recursion; from then on `Node` is known to
                # be recursive, so the second site keeps its `$ref`.
                'properties': {'a': walked_node, 'b': {'$ref': '#/$defs/Node'}},
            },
        },
        '$ref': '#/$defs/Wrapper',
    }


def test_inline_defs_recursive_ref_root_key_collides_with_a_def():
    """A root whose title already names a recursive `$def` gets a distinct key, not an overwrite.

    With recursive refs the output has to be `$defs` + `$ref`, and the root's key is derived from
    its `title` when it has no `$ref` of its own. If that title happens to match a definition, the
    root would otherwise clobber the definition it points at.
    """
    schema = {
        'type': 'object',
        'title': 'Node',
        'properties': {'child': {'$ref': '#/$defs/Node'}},
        '$defs': {
            'Node': {
                'type': 'object',
                'title': 'Node',
                'properties': {'child': {'$ref': '#/$defs/Node'}},
            }
        },
    }

    result = InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()

    assert result['$ref'] == '#/$defs/Node_root'
    assert set(result['$defs']) == {'Node', 'Node_root'}
    # The definition the root points at is intact, not overwritten by the root.
    assert result['$defs']['Node']['properties']['child'] == {'$ref': '#/$defs/Node'}


_NODE = {'type': 'object', 'properties': {'c': {'$ref': '#/$defs/Node'}}}


def _recursive_schema(x: JsonSchema, defs: dict[str, JsonSchema], title: str | None = None) -> JsonSchema:
    return {
        'type': 'object',
        'properties': {'n': {'$ref': '#/$defs/Node'}, 'x': x},
        '$defs': {'Node': _NODE, **defs},
        **({} if title is None else {'title': title}),
    }


def _recursive_output(x: JsonSchema, root_key: str, title: str | None = None) -> JsonSchema:
    root = {'type': 'object', 'properties': {'n': _NODE, 'x': x}, **({} if title is None else {'title': title})}
    return {'$defs': {'Node': _NODE, root_key: root}, '$ref': f'#/$defs/{root_key}'}


def _nullable_object_with(ref: str) -> JsonSchema:
    return {'type': ['object', 'null'], 'properties': {'y': {'$ref': ref}}}


@pytest.mark.parametrize(
    'schema,expected',
    [
        pytest.param(
            _recursive_schema(_nullable_object_with('#/$defs/root'), {'root': {'type': 'string'}}),
            _recursive_output(_nullable_object_with('#/$defs/root'), 'root_root'),
            id='type-list',
        ),
        pytest.param(
            _recursive_schema(_nullable_object_with('#/$defs/Thing'), {'Thing': {'type': 'string'}}, title='Thing'),
            _recursive_output(_nullable_object_with('#/$defs/Thing'), 'Thing_root', title='Thing'),
            id='title',
        ),
        pytest.param(
            _recursive_schema({'not': {'$ref': '#/$defs/root'}}, {'root': {'type': 'string'}}),
            _recursive_output({'not': {'type': 'string'}}, 'root'),
            id='under-not-is-written-out',
        ),
        pytest.param(
            _recursive_schema(
                _nullable_object_with('#/$defs/root/properties/a'),
                {'root': {'type': 'object', 'properties': {'a': {'type': 'string'}}}},
            ),
            _recursive_output(_nullable_object_with('#/$defs/root/properties/a'), 'root_root'),
            id='pointer-into-the-definition',
        ),
    ],
)
def test_inline_defs_root_never_takes_the_name_of_a_dropped_definition(schema: JsonSchema, expected: JsonSchema):
    """A `$ref` to a definition the output drops never binds to the root instead.

    Unit test: the claim is about the walker's output, and a cassette would only pin one provider's copy of it.
    """
    assert InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk() == expected


@pytest.mark.parametrize(
    'schema,expected',
    [
        pytest.param(
            _recursive_schema(_nullable_object_with('#/$defs/Code'), {'Code': {'type': 'string'}}),
            _recursive_output(_nullable_object_with('#/$defs/Code'), 'root'),
            id='ref-to-another-name',
        ),
        pytest.param(
            _recursive_schema({'type': 'string'}, {'root': {'type': 'string'}}),
            _recursive_output({'type': 'string'}, 'root'),
            id='no-ref-to-the-name',
        ),
        pytest.param(
            _recursive_schema(_nullable_object_with('#/$defs/root'), {}),
            _recursive_output(_nullable_object_with('#/$defs/root'), 'root'),
            id='ref-to-a-name-the-input-does-not-define',
        ),
        pytest.param(
            _recursive_schema({'const': {'$ref': '#/$defs/root'}}, {'root': {'type': 'string'}}),
            _recursive_output({'const': {'$ref': '#/$defs/root'}}, 'root'),
            id='ref-in-data',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'x': _nullable_object_with('#/$defs/root')},
                '$defs': {'root': {'type': 'string'}},
            },
            {'type': 'object', 'properties': {'x': _nullable_object_with('#/$defs/root')}},
            id='not-recursive',
        ),
    ],
)
def test_inline_defs_root_keeps_its_name_without_a_dropped_definition_to_collide_with(
    schema: JsonSchema, expected: JsonSchema
):
    """Unit test: the claim is about the walker's output, and a cassette would only pin one provider's copy of it."""
    assert InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk() == expected


def test_inline_defs_recursive_root_ref_from_title():
    """A recursive root with no `$ref` of its own goes under `$defs` by its `title`, which the root `$ref` names as is.

    Providers match a `$ref` to a name as written, so a `%` in the title is not escaped, and the `$ref` resolves
    because a name as written is looked up first.
    Unit test: the walker writes the `$ref` before any request is built.
    """
    schema: JsonSchema = {
        'type': 'object',
        'title': '10%Cash',
        'properties': {'child': {'$ref': '#/$defs/Node'}},
        '$defs': {'Node': {'type': 'object', 'properties': {'child': {'$ref': '#/$defs/Node'}}}},
    }

    result = InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()

    assert (result['$ref'], set(result['$defs'])) == ('#/$defs/10%Cash', {'Node', '10%Cash'})
    assert resolve_json_pointer(result, result['$ref']) is not None


@pytest.mark.parametrize(
    'json_schema, location',
    [
        pytest.param({'type': 'object', 'properties': {'x': 'string'}}, 'properties.x', id='direct'),
        pytest.param(
            {
                'type': 'object',
                'properties': {'a': {'$ref': '#/definitions/A'}},
                'definitions': {'A': {'type': 'object', 'properties': {'x': 'string'}}},
            },
            'definitions.A.properties.x',
            id='through-ref',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'a': {'$ref': '#/definitions/A%20B~1C'}},
                'definitions': {'A B/C': {'type': 'object', 'properties': {'x': 'string'}}},
            },
            'definitions.A%20B/C.properties.x',
            id='through-escaped-ref',
        ),
    ],
)
def test_agent_run_rejects_a_tool_schema_that_is_not_a_json_schema(json_schema: dict[str, Any], location: str):
    """A malformed hand-written tool schema fails the run with a `UserError` before any request is made.

    A node only reachable through a `$ref` (draft-07 `definitions`) is found while walking, not up front, and
    still gets the tool name.

    The error names the tool, which is known at the `prepare_request` call site but not to the transformer.
    Provider-agnostic: `FunctionModel` with a profile that installs the inlining transformer stands in for
    Google/Bedrock, which are the providers that inline `$defs`. Not a VCR test because the rejection happens
    in `prepare_request`, before there is a request to record; the model function asserts it is never reached.
    """

    def never_called(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise AssertionError('the model must not be called for a tool with an invalid schema')  # pragma: no cover

    def lookup(**_kwargs: Any) -> str:
        raise AssertionError('the tool must not be called for a tool with an invalid schema')  # pragma: no cover

    model = FunctionModel(never_called, profile=ModelProfile(json_schema_transformer=InlineDefsJsonSchemaTransformer))
    tool = Tool.from_schema(
        lookup,
        name='lookup',
        description='A tool whose schema puts the type name where a subschema belongs.',
        json_schema=json_schema,
    )
    agent = Agent(model, tools=[tool])

    with pytest.raises(UserError) as exc_info:
        agent.run_sync('hi')

    assert str(exc_info.value) == (
        f"Tool 'lookup': Invalid JSON Schema at `{location}`: a schema must be an object or a boolean, got 'string'"
    )


ADDRESS_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {'street': {'type': 'string'}, 'city': {'type': 'string'}},
    'required': ['street', 'city'],
    'additionalProperties': False,
}

# The input schema the MCP TypeScript SDK sends for a zod v3 tool `{ from: Address, to: Address }`: its
# `zod-to-json-schema` defaults point the reused subschema at its first occurrence instead of `$defs`.
MCP_POINTER_REF_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {'from': ADDRESS_SCHEMA, 'to': {'$ref': '#/properties/from'}},
    'required': ['from', 'to'],
    'additionalProperties': False,
    '$schema': 'http://json-schema.org/draft-07/schema#',
}


@pytest.mark.parametrize(
    'schema,expected',
    [
        pytest.param(
            MCP_POINTER_REF_SCHEMA,
            {**MCP_POINTER_REF_SCHEMA, 'properties': {'from': ADDRESS_SCHEMA, 'to': ADDRESS_SCHEMA}},
            id='sibling-property',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {
                    'list': {'type': 'array', 'items': ADDRESS_SCHEMA},
                    'one': {'$ref': '#/properties/list/items', 'description': 'One address'},
                },
            },
            {
                'type': 'object',
                'properties': {
                    'list': {'type': 'array', 'items': ADDRESS_SCHEMA},
                    'one': {**ADDRESS_SCHEMA, 'description': 'One address'},
                },
            },
            id='array-items-with-sibling-keyword',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'from': {'$ref': '#/definitions/Address'}},
                'definitions': {'Address': ADDRESS_SCHEMA},
            },
            {
                'type': 'object',
                'properties': {'from': ADDRESS_SCHEMA},
                'definitions': {'Address': ADDRESS_SCHEMA},
            },
            id='draft-07-definitions',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {
                    'a/b~c': {'type': 'array', 'prefixItems': [{'type': 'integer'}, ADDRESS_SCHEMA]},
                    'to': {'$ref': '#/properties/a~1b~0c/prefixItems/1'},
                },
            },
            {
                'type': 'object',
                'properties': {
                    'a/b~c': {'type': 'array', 'prefixItems': [{'type': 'integer'}, ADDRESS_SCHEMA]},
                    'to': ADDRESS_SCHEMA,
                },
            },
            id='escaped-tokens-and-list-index',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'from address': ADDRESS_SCHEMA, 'to': {'$ref': '#/properties/from%20address'}},
            },
            {'type': 'object', 'properties': {'from address': ADDRESS_SCHEMA, 'to': ADDRESS_SCHEMA}},
            id='percent-encoded-token',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {
                    'from address': ADDRESS_SCHEMA,
                    'from%20address': {'type': 'integer'},
                    'to': {'$ref': '#/properties/from%20address'},
                },
            },
            {
                'type': 'object',
                'properties': {
                    'from address': ADDRESS_SCHEMA,
                    'from%20address': {'type': 'integer'},
                    'to': {'type': 'integer'},
                },
            },
            id='raw-token-wins-over-percent-decoded',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {
                    '%20/': ADDRESS_SCHEMA,
                    ' /': {'type': 'integer'},
                    '%20~1': {'type': 'boolean'},
                    'to': {'$ref': '#/properties/%2520%7E1'},
                },
            },
            {
                'type': 'object',
                'properties': {
                    '%20/': ADDRESS_SCHEMA,
                    ' /': {'type': 'integer'},
                    '%20~1': {'type': 'boolean'},
                    'to': ADDRESS_SCHEMA,
                },
            },
            id='percent-decoded-once-before-tilde',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {
                    'a/b': ADDRESS_SCHEMA,
                    'a': {'b': {'type': 'integer'}},
                    'to': {'$ref': '#/properties/a%2Fb'},
                },
            },
            {
                'type': 'object',
                'properties': {
                    'a/b': ADDRESS_SCHEMA,
                    'a': {'b': {'type': 'integer'}},
                    'to': ADDRESS_SCHEMA,
                },
            },
            id='percent-encoded-slash-in-token',
        ),
        pytest.param(
            {'type': 'object', 'properties': {'from': True, 'to': {'$ref': '#/properties/from'}}},
            {'type': 'object', 'properties': {'from': True, 'to': {}}},
            id='boolean-true-target',
        ),
        pytest.param(
            {'type': 'object', 'properties': {'from': False, 'to': {'$ref': '#/properties/from'}}},
            {'type': 'object', 'properties': {'from': False, 'to': {'not': {}}}},
            id='boolean-false-target',
        ),
    ],
)
def test_inline_defs_resolves_json_pointer_refs(schema: dict[str, Any], expected: dict[str, Any]):
    """A local JSON-pointer `$ref` (RFC 6901) is inlined like a `$defs` one.

    Unit test: the pointer is resolved by the walker itself; a cassette would only pin one provider's
    copy of the resulting payload.
    """
    assert InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk() == expected


@pytest.mark.parametrize(
    'schema,ref',
    [
        pytest.param(
            {
                'type': 'object',
                'properties': {'name': {'type': 'string'}, 'children': {'type': 'array', 'items': {'$ref': '#'}}},
            },
            '#',
            id='root',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {
                    'tree': {
                        'type': 'object',
                        'properties': {'children': {'type': 'array', 'items': {'$ref': '#/properties/tree'}}},
                    }
                },
            },
            '#/properties/tree',
            id='ancestor',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'tree': {'$ref': '#/definitions/Tree'}},
                'definitions': {
                    'Tree': {
                        'type': 'object',
                        'properties': {'children': {'type': 'array', 'items': {'$ref': '#/definitions/Tree'}}},
                    }
                },
            },
            '#/definitions/Tree',
            id='draft-07-definitions',
        ),
    ],
)
def test_inline_defs_recursive_json_pointer_ref_raises(schema: dict[str, Any], ref: str):
    """A recursive JSON pointer has no `$defs` name to keep it as a `$ref` under, so inlining refuses it.

    Unit test: the walker raises before any request is built.
    """
    with pytest.raises(UserError, match=f'^Recursive JSON pointer `\\$ref` {re.escape(repr(ref))} '):
        InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()


@pytest.mark.parametrize(
    'ref',
    [
        '#/properties/missing',
        '#/required/9',
        '#/properties/t/prefixItems/01',
        '#/properties/t/prefixItems/\u0661',
        '#/required/\u00b2',
        pytest.param('#/properties/t/prefixItems/' + '1' * 4301, id='index-past-int-digit-limit'),
        '#/required/0',
        '#/$defs/Missing',
    ],
)
def test_inline_defs_dangling_ref_raises(ref: str):
    """A `$ref` that resolves to no schema object raises rather than inlining something else.

    RFC 6901 array indexes are ASCII digits without a leading zero. Under a looser digit check, `01` and an
    Arabic-Indic `1` would reach `prefixItems[1]`, and a superscript `2` passes `str.isdigit()` but crashes `int()`,
    as does an index longer than Python's integer string conversion limit.
    Unit test: the walker raises before any request is built.
    """
    schema = {
        'type': 'object',
        'properties': {
            'a': {'type': 'string'},
            't': {'type': 'array', 'prefixItems': [{'type': 'integer'}, {'type': 'string'}]},
            'b': {'$ref': ref},
        },
        'required': ['a'],
    }

    with pytest.raises(
        UserError, match=f'^Could not find \\$ref definition for {re.escape(ref.removeprefix("#/$defs/"))}$'
    ):
        InlineDefsJsonSchemaTransformer(schema).walk()


@pytest.mark.parametrize('name', ['10%Cash', '50%off', 'a%20b'])
@pytest.mark.parametrize(
    'keyword,expected',
    [
        ('properties', snapshot({'type': 'object', 'properties': {'a': {'const': 'x'}}, 'required': ['a']})),
        (
            'not',
            snapshot(
                {'type': 'object', 'properties': {'a': {'type': 'string', 'not': {'const': 'x'}}}, 'required': ['a']}
            ),
        ),
    ],
)
def test_inline_defs_resolves_a_name_with_percent_as_written(name: str, keyword: str, expected: JsonSchema):
    """A `$defs` name that holds a `%` is matched as written, as providers match it, also under a keyword the walk skips.

    `10%Cash` is no valid escape and `a%20b` is one for `a b`: the name as written is looked up first, so both resolve.
    Unit test: the walker inlines the `$ref` before any request is built.
    """
    reference: JsonSchema = {'$ref': f'#/$defs/{name}'}
    field: JsonSchema = reference if keyword == 'properties' else {'type': 'string', 'not': reference}
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'a': field},
        'required': ['a'],
        '$defs': {name: {'const': 'x'}},
    }

    result = InlineDefsJsonSchemaTransformer(schema).walk()

    assert result == expected


def test_inline_defs_unwalked_ref_to_literal_percent_name_beside_recursive_def():
    """An unwalked `$ref` to a definition named with a literal `%XX` keeps its target beside a recursive definition.

    The output check reads the surviving `$ref` as written: the recursive definition it decodes to is a different
    definition, so the pass that writes the literal target out must still run, as it did before percent-decoding.
    Unit test: the walker inlines before any request is built.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'x': {'$ref': '#/$defs/aAb'},
            'y': {'not': {'$ref': '#/$defs/a%41b'}},
        },
        '$defs': {
            'a%41b': {'type': 'string'},
            'aAb': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/aAb'}}},
        },
    }

    result = InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()

    assert result == snapshot(
        {
            '$defs': {
                'aAb': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/aAb'}}},
                'root': {
                    'type': 'object',
                    'properties': {
                        'x': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/aAb'}}},
                        'y': {'not': {'type': 'string'}},
                    },
                },
            },
            '$ref': '#/$defs/root',
        }
    )


def test_inline_defs_unwalked_nested_pointer_is_not_a_definition_name():
    """An unwalked multi-token `$ref` is followed as a nested pointer, not decoded whole into a definition name.

    `#/$defs/A/properties/f%41b` (the integer in `A.properties`) must not select the definition literally named
    `A/properties/fAb`. Unit test: the walker inlines before any request is built.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'x': {'$ref': '#/$defs/aAb'},
            'y': {'not': {'$ref': '#/$defs/A/properties/f%41b'}},
        },
        '$defs': {
            'A': {'type': 'object', 'properties': {'f%41b': {'type': 'integer'}}},
            'A/properties/fAb': {'type': 'string'},
            'aAb': {'type': 'object'},
        },
    }

    assert InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk() == snapshot(
        {'type': 'object', 'properties': {'x': {'type': 'object'}, 'y': {'not': {'type': 'integer'}}}}
    )


def test_inline_defs_percent_ref_with_invalid_utf8_bytes_names_no_definition():
    """`%XX` bytes that are not UTF-8 name no member, so the token is read as written and the `$ref` dangles.

    The valid encoding of U+FFFD is `%EF%BF%BD`. Unit test: the walker raises before any request is built.
    """
    schema: JsonSchema = {'$ref': '#/$defs/a%FFb', '$defs': {'a\ufffdb': {'const': 'wrong'}}}

    with pytest.raises(UserError, match=r'^Could not find \$ref definition for a%FFb$'):
        InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()

    schema['$ref'] = '#/$defs/a%EF%BF%BDb'
    assert InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk() == {'const': 'wrong'}


def test_inline_defs_resolves_percent_encoded_array_index():
    """A percent-encoded array index token resolves like the index as written; a leading zero still does not.

    Unit test: the walker inlines before any request is built.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'value': {'$ref': '#/x/%30'}},
        'required': ['value'],
        'x': [{'const': 'ok'}],
    }

    assert InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk() == snapshot(
        {
            'type': 'object',
            'properties': {'value': {'const': 'ok'}},
            'required': ['value'],
            'x': [{'const': 'ok'}],
        }
    )

    schema['properties'] = {'value': {'$ref': '#/x/%30%30'}}
    with pytest.raises(UserError, match=r'^Could not find \$ref definition for #/x/%30%30$'):
        InlineDefsJsonSchemaTransformer(deepcopy(schema)).walk()


def test_non_inlining_transformer_keeps_json_pointer_refs():
    """Only the inlining path resolves JSON pointers; every other transformer passes the `$ref` through.

    Unit test: pins that the walker leaves the schema as it was, which no single provider request shows.
    """
    assert _PassthroughTransformer(deepcopy(MCP_POINTER_REF_SCHEMA)).walk() == MCP_POINTER_REF_SCHEMA


def test_json_pointer_ref_tool_with_inlining_profile():
    """A tool defined from an MCP-shaped schema with a JSON-pointer `$ref` reaches an inlining model.

    `FunctionModel` rather than VCR: the profiles that inline `$defs` (Meta, Qwen, Amazon) are served
    by many providers, and the failure is in preparing the request, before any provider is involved.
    """

    def ship_order(**kwargs: Any) -> str:
        return 'shipped'  # pragma: no cover

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.function_tools[0].parameters_json_schema == snapshot(
            {
                'type': 'object',
                'properties': {
                    'from': {
                        'type': 'object',
                        'properties': {'street': {'type': 'string'}, 'city': {'type': 'string'}},
                        'required': ['street', 'city'],
                        'additionalProperties': False,
                    },
                    'to': {
                        'type': 'object',
                        'properties': {'street': {'type': 'string'}, 'city': {'type': 'string'}},
                        'required': ['street', 'city'],
                        'additionalProperties': False,
                    },
                },
                'required': ['from', 'to'],
                'additionalProperties': False,
                '$schema': 'http://json-schema.org/draft-07/schema#',
            }
        )
        return ModelResponse(parts=[TextPart('done')])

    tool = Tool.from_schema(ship_order, name='ship_order', description=None, json_schema=MCP_POINTER_REF_SCHEMA)
    agent = Agent(FunctionModel(model_function, profile=meta_model_profile('llama-3.3-70b')), tools=[tool])

    assert agent.run_sync('ship it').output == 'done'


def test_inline_defs_resolves_property_names_ref_through_tool_preparation():
    """A named dict key type reaches the model with its property-name definition inlined."""

    def accept_values(values: dict[Key, int]) -> str:
        return 'accepted'  # pragma: no cover

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.function_tools[0].parameters_json_schema == snapshot(
            {
                'type': 'object',
                'properties': {
                    'values': {
                        'type': 'object',
                        'additionalProperties': {'type': 'integer'},
                        'propertyNames': {'type': 'string'},
                    }
                },
                'required': ['values'],
                'additionalProperties': False,
            }
        )
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_function, profile=meta_model_profile('llama-3.3-70b')),
        tools=[accept_values],
    )
    assert agent.run_sync('accept').output == 'done'


@pytest.mark.parametrize(
    ('prefer_inlined_defs', 'expected'),
    [
        (
            True,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {
                        'values': {
                            'additionalProperties': {'type': 'integer'},
                            'propertyNames': {'type': 'string'},
                            'type': 'object',
                            'properties': {},
                        }
                    },
                    'required': ['values'],
                    'type': 'object',
                }
            ),
        ),
        (
            False,
            snapshot(
                {
                    'additionalProperties': False,
                    'properties': {
                        'values': {
                            'additionalProperties': {'type': 'integer'},
                            'propertyNames': {'$ref': '#/$defs/Key'},
                            'type': 'object',
                            'properties': {},
                        }
                    },
                    'required': ['values'],
                    'type': 'object',
                    '$defs': {'Key': {'type': 'string'}},
                }
            ),
        ),
    ],
)
def test_property_names_ref_through_tool_preparation_follows_prefer_inlined_defs(
    prefer_inlined_defs: bool, expected: JsonSchema
):
    """A transformer that drops `$defs` inlines the `$ref` under `propertyNames`; one that keeps them leaves both alone.

    A recording can't check this: cassettes match on method and URI, not the request body.
    """

    class InliningOpenAIJsonSchemaTransformer(OpenAIJsonSchemaTransformer):
        def __init__(self, schema: JsonSchema, *, strict: bool | None = None):
            super().__init__(schema, strict=strict)
            self.prefer_inlined_defs = True

    def accept_values(values: dict[Key, int]) -> str:
        return 'accepted'  # pragma: no cover

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.function_tools[0].parameters_json_schema == expected
        return ModelResponse(parts=[TextPart('done')])

    transformer = InliningOpenAIJsonSchemaTransformer if prefer_inlined_defs else OpenAIJsonSchemaTransformer
    profile = ModelProfile(json_schema_transformer=transformer)
    agent = Agent(FunctionModel(model_function, profile=profile), tools=[accept_values])
    assert agent.run_sync('accept').output == 'done'


def test_inline_defs_resolves_a_contains_ref():
    """Pydantic does not emit `contains`, so this walker-only branch needs direct coverage."""
    schema: JsonSchema = {
        'type': 'array',
        'contains': {'$ref': '#/$defs/Positive'},
        '$defs': {'Positive': {'type': 'integer', 'minimum': 1}},
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == snapshot(
        {'type': 'array', 'contains': {'type': 'integer', 'minimum': 1}}
    )


def test_inline_defs_subclass_transforms_a_keyword_ref_once():
    """A `$ref` under `propertyNames` or `contains` is walked once, so a subclass's `transform()` runs on it once.

    A recording can't check this: cassettes match on method and URI, not the request body.
    """

    class MarkingTransformer(InlineDefsJsonSchemaTransformer):
        def transform(self, schema: JsonSchema) -> JsonSchema:
            if 'description' in schema:
                schema['description'] += '!'
            return schema

    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'keyed': {'type': 'object', 'propertyNames': {'$ref': '#/$defs/Key'}},
            'listed': {'type': 'array', 'contains': {'$ref': '#/$defs/Key'}},
            'key': {'$ref': '#/$defs/Key'},
        },
        '$defs': {'Key': {'type': 'string', 'description': 'key'}},
    }
    assert MarkingTransformer(schema).walk() == snapshot(
        {
            'type': 'object',
            'properties': {
                'keyed': {'type': 'object', 'propertyNames': {'type': 'string', 'description': 'key!'}},
                'listed': {'type': 'array', 'contains': {'type': 'string', 'description': 'key!'}},
                'key': {'type': 'string', 'description': 'key!'},
            },
        }
    )


def test_inline_defs_writes_out_a_ref_under_a_keyword_the_walk_does_not_enter():
    """A `$ref` under `not`, `if`/`then`/`else` or `dependentSchemas` is replaced by its definition as written.

    The walk leaves those subschemas as written, so the definition goes in as written too, with the `$ref`'s other
    keywords merged over it, and `transform()` doesn't run on it. At a position the walk enters, the same definition is
    transformed as before. Unit test: a cassette matches on method and URI, not on the schema in the request body.
    """

    class MarkingTransformer(InlineDefsJsonSchemaTransformer):
        def transform(self, schema: JsonSchema) -> JsonSchema:
            if 'description' in schema:
                schema['description'] += '!'
            return schema

    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'username': {'type': 'string', 'not': {'$ref': '#/$defs/Reserved'}},
            'role': {'$ref': '#/$defs/Reserved'},
            'address': {
                'type': 'object',
                'properties': {'country': {'type': 'string'}, 'zip': {'type': 'string'}},
                'if': {'$ref': '#/$defs/Domestic'},
                'then': {'$ref': '#/$defs/Zip', 'required': ['zip']},
                'dependentSchemas': {'zip': {'$ref': '#/$defs/Zip'}},
            },
        },
        '$defs': {
            'Reserved': {'description': 'a reserved name', 'enum': ['admin', 'root']},
            'Domestic': {'properties': {'country': {'const': 'US'}}},
            'Zip': {'properties': {'zip': {'pattern': '^[0-9]{5}$'}}},
        },
    }
    assert MarkingTransformer(schema).walk() == snapshot(
        {
            'type': 'object',
            'properties': {
                'username': {'type': 'string', 'not': {'description': 'a reserved name', 'enum': ['admin', 'root']}},
                'role': {'description': 'a reserved name!', 'enum': ['admin', 'root']},
                'address': {
                    'type': 'object',
                    'properties': {'country': {'type': 'string'}, 'zip': {'type': 'string'}},
                    'if': {'properties': {'country': {'const': 'US'}}},
                    'then': {'properties': {'zip': {'pattern': '^[0-9]{5}$'}}, 'required': ['zip']},
                    'dependentSchemas': {'zip': {'properties': {'zip': {'pattern': '^[0-9]{5}$'}}}},
                },
            },
        }
    )


def test_inline_defs_keeps_a_recursive_ref_under_a_keyword_the_walk_does_not_enter():
    """A `$ref` under `not` that leads back into its own definition stays, and the definition goes under `$defs`.

    A recursive definition can't be written out in full, so the `$ref` that closes the cycle stays and the output takes
    the `$defs` + `$ref` shape the walk gives a recursive definition it enters. The definition there is as written,
    like the rest of what's under `not`. Unit test: a cassette matches on method and URI, not on the request body.
    """
    chain: JsonSchema = {
        'type': 'object',
        'properties': {'child': {'$ref': '#/$defs/Chain'}},
        'required': ['child'],
    }
    schema: JsonSchema = {
        'type': 'object',
        'title': 'Tree',
        'properties': {'node': {'type': 'object', 'not': {'$ref': '#/$defs/Chain'}}},
        '$defs': {'Chain': chain},
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == snapshot(
        {
            '$defs': {
                'Chain': chain,
                'Tree': {
                    'type': 'object',
                    'title': 'Tree',
                    'properties': {'node': {'type': 'object', 'not': chain}},
                },
            },
            '$ref': '#/$defs/Tree',
        }
    )


def test_inline_defs_leaves_a_ref_under_not_that_already_resolves():
    """A `$ref` under `not` to a recursive definition the output keeps under `$defs` already resolves, so it stays.

    `transform()` changes nothing in the definition here, so the `$ref` can share the walked copy and the output stays
    as it was. Unit test: a cassette matches on method and URI, not on the request body.
    """
    node: JsonSchema = {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/Node'}}}
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'child': {'$ref': '#/$defs/Node'}, 'other': {'type': 'object', 'not': {'$ref': '#/$defs/Node'}}},
        '$defs': {'Node': node},
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == snapshot(
        {
            '$defs': {
                'Node': node,
                'root': {
                    'type': 'object',
                    'properties': {'child': node, 'other': {'type': 'object', 'not': {'$ref': '#/$defs/Node'}}},
                },
            },
            '$ref': '#/$defs/root',
        }
    )


def test_inline_defs_leaves_a_ref_in_data_alone():
    """A `$ref` inside `examples`, `default`, `enum` or `const` is data, not a subschema, so it isn't written out.

    Unit test: a cassette matches on method and URI, not on the request body.
    """
    data = {'$ref': '#/$defs/Empty'}
    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'value': {
                'not': {'$ref': '#/$defs/Empty'},
                'examples': [data],
                'default': data,
                'enum': [data, 'other'],
            },
            'fixed': {'const': data},
        },
        '$defs': {'Empty': {'const': ''}},
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == snapshot(
        {
            'type': 'object',
            'properties': {
                'value': {'not': {'const': ''}, 'examples': [data], 'default': data, 'enum': [data, 'other']},
                'fixed': {'const': data},
            },
        }
    )


def test_inline_defs_writes_out_a_json_pointer_into_defs_under_not():
    """A JSON pointer `$ref` into a definition, under `not`, is replaced by the subschema it points at, as written.

    Unit test: a cassette matches on method and URI, not on the request body.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'nickname': {'type': 'string', 'not': {'$ref': '#/$defs/User/properties/name'}}},
        '$defs': {'User': {'type': 'object', 'properties': {'name': {'type': 'string', 'maxLength': 2}}}},
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == snapshot(
        {
            'type': 'object',
            'properties': {'nickname': {'type': 'string', 'not': {'type': 'string', 'maxLength': 2}}},
        }
    )


def test_inline_defs_leaves_a_ref_under_not_it_cannot_write_out():
    """A `$ref` under `not` to a missing definition, or a JSON pointer that leads back to itself, stays a `$ref`.

    A pointer that closes a cycle names no definition the output could keep, so it stays after one level is written
    out, as does a `$ref` to a definition that doesn't exist. A recursive definition nothing refers to isn't added to
    the output. Unit test: a cassette matches on method and URI, not on the request body.
    """
    loop = '#/$defs/Loop/properties/next'
    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'missing': {'type': 'string', 'not': {'$ref': '#/$defs/Missing'}},
            'loop': {'type': 'object', 'not': {'$ref': loop}},
        },
        '$defs': {
            'Loop': {'type': 'object', 'properties': {'next': {'not': {'$ref': loop}}}},
            'Unused': {'not': {'$ref': '#/$defs/Unused'}},
        },
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == snapshot(
        {
            'type': 'object',
            'properties': {
                'missing': {'type': 'string', 'not': {'$ref': '#/$defs/Missing'}},
                'loop': {'type': 'object', 'not': {'not': {'$ref': '#/$defs/Loop/properties/next'}}},
            },
        }
    )


def test_inline_defs_leaves_every_ref_under_not_when_writing_them_out_passes_the_value_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    """When writing out the `$ref`s under `not` would take the schema past the value limit, none is written out.

    The walk doesn't inline a `$ref` there, so such a schema didn't raise before, and doesn't now: it goes out as the
    walk left it, without its `$defs`, so each `$ref` points at nothing. Unit test: the limit is reached while the
    schema is prepared, before any provider is involved.
    """
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', _VALUE_LIMIT, raising=False)
    levels = _VALUE_LIMIT.bit_length()
    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'x': {'not': {'$ref': f'#/$defs/D{levels}'}},
            'code': {'type': 'string', 'not': {'$ref': '#/$defs/Short'}},
        },
        '$defs': {**_doubling_chain(levels)['$defs'], 'Short': {'type': 'string', 'maxLength': 2}},
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == {
        'type': 'object',
        'properties': {
            'x': {'not': {'$ref': f'#/$defs/D{levels}'}},
            'code': {'type': 'string', 'not': {'$ref': '#/$defs/Short'}},
        },
    }


def test_inline_defs_writes_out_only_the_definitions_the_walk_reaches(monkeypatch: pytest.MonkeyPatch):
    """A definition nothing refers to isn't written out, so it can't push the schema past the value limit.

    Unit test: the limit is reached while the schema is prepared, before any provider is involved.
    """
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', _VALUE_LIMIT, raising=False)
    levels = _VALUE_LIMIT.bit_length()
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'code': {'type': 'string', 'not': {'$ref': '#/$defs/Short'}}},
        '$defs': {
            **_doubling_chain(levels)['$defs'],
            'Unused': {'not': {'$ref': f'#/$defs/D{levels}'}},
            'Short': {'type': 'string', 'maxLength': 2},
        },
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == snapshot(
        {'type': 'object', 'properties': {'code': {'type': 'string', 'not': {'type': 'string', 'maxLength': 2}}}}
    )


def test_inline_defs_counts_a_ref_written_out_in_a_definition_once(monkeypatch: pytest.MonkeyPatch):
    """A definition written out inside one the walk inlines counts once toward the value limit, not twice.

    `Reserved` alone is over half the limit, so counting it again inside `User` would pass the limit and leave the
    `$ref` pointing at nothing. Unit test: the limit is reached while the schema is prepared, before any provider is
    involved.
    """
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', _VALUE_LIMIT, raising=False)
    reserved = list(range(_VALUE_LIMIT * 3 // 5))
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'user': {'$ref': '#/$defs/User'}},
        '$defs': {
            'User': {'type': 'object', 'properties': {'name': {'type': 'string', 'not': {'$ref': '#/$defs/Reserved'}}}},
            'Reserved': {'enum': reserved},
        },
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == {
        'type': 'object',
        'properties': {
            'user': {'type': 'object', 'properties': {'name': {'type': 'string', 'not': {'enum': reserved}}}}
        },
    }


def test_inline_defs_leaves_a_ref_under_not_when_writing_it_out_recurses_too_deep():
    """A chain of definitions under `not` too deep to write out stays as the walk left it, rather than raising.

    The walk never enters `not`, so the chain didn't raise before. Unit test: the recursion happens while the schema
    is prepared, before any provider is involved.
    """
    depth = sys.getrecursionlimit()
    defs: JsonSchema = {'D0': {'type': 'string'}}
    for i in range(1, depth):
        defs[f'D{i}'] = {'not': {'$ref': f'#/$defs/D{i - 1}'}}
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'x': {'not': {'$ref': f'#/$defs/D{depth - 1}'}}},
        '$defs': defs,
    }
    assert InlineDefsJsonSchemaTransformer(schema).walk() == {
        'type': 'object',
        'properties': {'x': {'not': {'$ref': f'#/$defs/D{depth - 1}'}}},
    }


@pytest.mark.skipif(not provider_imports_successful(), reason='provider packages not installed')
@pytest.mark.parametrize('model_name', ['us.zai.glm-5.3', 'minimax.minimax-m2'])
def test_strict_bedrock_inlining_keeps_what_a_ref_under_not_rejects(model_name: str):
    """A strict Bedrock transformer that inlines `$defs` keeps the bounds of a definition written out under `not`.

    In strict mode these transformers move `minimum` into `description`. Under `not`, that would turn "anything but a
    bulk quantity" into "anything but an integer", so the definition goes in as written instead. Unit test: Bedrock
    validates the arguments the model produces, not the schema, so a recording wouldn't show the constraint changing.
    """
    profile = BedrockProvider.model_profile(model_name)
    assert profile is not None
    transformer_cls = profile.get('json_schema_transformer')
    assert transformer_cls is not None
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'quantity': {'type': 'integer', 'not': {'$ref': '#/$defs/Bulk'}}},
        'required': ['quantity'],
        '$defs': {'Bulk': {'type': 'integer', 'minimum': 100}},
    }

    walked = transformer_cls(schema, strict=True).walk()
    validator = validator_for(walked)(walked)
    assert validator.is_valid({'quantity': 5})
    assert not validator.is_valid({'quantity': 500})


@pytest.mark.skipif(not provider_imports_successful(), reason='provider packages not installed')
@pytest.mark.parametrize('model_name', ['us.zai.glm-5.3', 'minimax.minimax-m2'])
def test_strict_bedrock_inlining_keeps_the_root_definition_a_ref_under_not_leads_back_to(model_name: str):
    """A root `$ref` to a definition that a `$ref` under `not` leads back to keeps that definition as written.

    The walked root goes under a name of its own, so the `$ref` under `not` doesn't reach the copy whose `minimum`
    moved into `description`. Unit test: Bedrock validates the arguments the model produces, not the schema, so a
    recording wouldn't show the constraint changing.
    """
    profile = BedrockProvider.model_profile(model_name)
    assert profile is not None
    transformer_cls = profile.get('json_schema_transformer')
    assert transformer_cls is not None
    schema: JsonSchema = {
        '$ref': '#/$defs/Node',
        '$defs': {
            'Node': {
                'type': 'object',
                'properties': {'n': {'type': 'integer', 'minimum': 0}, 'child': {'not': {'$ref': '#/$defs/Node'}}},
                'required': ['n'],
            }
        },
    }

    walked = transformer_cls(schema, strict=True).walk()
    validator = validator_for(walked)(walked)
    assert validator.is_valid({'n': 1, 'child': {'n': -1}})
    assert not validator.is_valid({'n': 1, 'child': {'n': 1}})


@pytest.mark.skipif(not provider_imports_successful(), reason='provider packages not installed')
@pytest.mark.parametrize('model_name', ['us.zai.glm-5.3', 'minimax.minimax-m2'])
def test_strict_bedrock_inlining_keeps_what_a_ref_under_not_to_a_recursive_definition_rejects(model_name: str):
    """A recursive definition the walk keeps and transforms stays as written for a `$ref` to it under `not`.

    Unit test: Bedrock validates the arguments the model produces, not the schema, so a recording wouldn't show the
    constraint changing.
    """
    profile = BedrockProvider.model_profile(model_name)
    assert profile is not None
    transformer_cls = profile.get('json_schema_transformer')
    assert transformer_cls is not None
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'root': {'$ref': '#/$defs/Node'}},
        '$defs': {
            'Node': {
                'type': 'object',
                'properties': {
                    'n': {'type': 'integer', 'minimum': 0},
                    'next': {'$ref': '#/$defs/Node'},
                    'child': {'not': {'$ref': '#/$defs/Node'}},
                },
                'required': ['n'],
            }
        },
    }

    walked = transformer_cls(schema, strict=True).walk()
    validator = validator_for(walked)(walked)
    assert validator.is_valid({'root': {'n': 1, 'child': {'n': -1}}})
    assert not validator.is_valid({'root': {'n': 1, 'child': {'n': 1}}})


class _DropMinimumTransformer(InlineDefsJsonSchemaTransformer):
    def transform(self, schema: JsonSchema) -> JsonSchema:
        schema.pop('minimum', None)
        return schema


def test_inline_defs_keeps_as_written_each_definition_that_leads_to_a_transformed_one():
    """A definition `transform()` left alone is kept as written too when it `$ref`s one `transform()` changed.

    `Outer` reads the same transformed, but its `$ref` to `Inner` must lead to `Inner` as written under `not`. A name
    the schema already uses gets a number, and `Plain`, which nothing changes, keeps its one copy. Unit test: a cassette
    matches on method and URI, not on the schema in the request body.
    """

    def node(**properties: JsonSchema) -> JsonSchema:
        return {'type': 'object', 'properties': properties}

    schema = node(
        inner={'$ref': '#/$defs/Inner'},
        outer={'$ref': '#/$defs/Outer'},
        plain={'$ref': '#/$defs/Plain'},
        taken={'$ref': '#/$defs/Inner_as_written'},
        guard={'not': {'$ref': '#/$defs/Outer'}},
        other={'not': {'$ref': '#/$defs/Plain'}},
    ) | {
        '$defs': {
            'Inner': node(n={'type': 'integer', 'minimum': 0}, next={'$ref': '#/$defs/Inner'}),
            'Outer': node(inner={'$ref': '#/$defs/Inner'}, next={'$ref': '#/$defs/Outer'}),
            'Plain': node(next={'$ref': '#/$defs/Plain'}),
            'Inner_as_written': {'type': 'string'},
        }
    }

    walked = _DropMinimumTransformer(schema).walk()

    assert set(walked['$defs']) == {
        'Inner',
        'Inner_as_written_2',
        'Outer',
        'Outer_as_written',
        'Plain',
        'root',
    }
    validator = validator_for(walked)(walked)
    assert validator.is_valid({'guard': {'inner': {'n': -1}}})
    assert not validator.is_valid({'guard': {'inner': {'n': 1}}})


@pytest.mark.parametrize('order', [('x', 'y'), ('y', 'x')])
def test_inline_defs_keeps_as_written_a_definition_that_refs_a_transformed_one_whatever_the_walk_order(
    order: tuple[str, str],
):
    """`X` `$ref`s the changed `Y` instead of inlining it when the walk reaches `Y` first, and is still kept as written.

    Unit test: a cassette matches on method and URI, not on the schema in the request body.
    """
    refs: dict[str, JsonSchema] = {'x': {'$ref': '#/$defs/X'}, 'y': {'$ref': '#/$defs/Y'}}
    schema: JsonSchema = {
        'type': 'object',
        'properties': {**{name: refs[name] for name in order}, 'guard': {'not': {'$ref': '#/$defs/X'}}},
        '$defs': {
            'X': {'type': 'object', 'properties': {'self': refs['x'], 'y': refs['y']}},
            'Y': {'type': 'object', 'properties': {'x': refs['x'], 'n': {'type': 'integer', 'minimum': 0}}},
        },
    }

    walked = _DropMinimumTransformer(schema).walk()

    validator = validator_for(walked)(walked)
    assert validator.is_valid({'guard': {'y': {'n': -1}}})
    assert not validator.is_valid({'guard': {'y': {'n': 1}}})


@pytest.mark.parametrize(
    'keyword,value',
    [('title', 'N'), ('$comment', 'N'), ('examples', 'N'), ('discriminator', {'propertyName': 's'})],
)
def test_inline_defs_makes_no_as_written_copy_where_only_an_annotation_is_dropped(keyword: str, value: object):
    """A definition whose only change is a dropped annotation accepts the same values, so one copy serves.

    Not a VCR test: a cassette matches on method and URI, not on the schema in the request body.
    """

    class _DropAnnotationTransformer(InlineDefsJsonSchemaTransformer):
        def transform(self, schema: JsonSchema) -> JsonSchema:
            schema.pop(keyword, None)
            return schema

    ref: JsonSchema = {'$ref': '#/$defs/N'}
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'a': ref, 'b': {'not': ref}},
        '$defs': {'N': {keyword: value, 'type': 'object', 'properties': {'s': ref}}},
    }

    walked = _DropAnnotationTransformer(schema).walk()

    node: JsonSchema = {'type': 'object', 'properties': {'s': ref}}
    assert walked == {
        '$defs': {'N': node, 'root': {'type': 'object', 'properties': {'a': node, 'b': {'not': ref}}}},
        '$ref': '#/$defs/root',
    }


@pytest.mark.parametrize('name', ['title', '$comment', 'examples', 'discriminator'])
def test_inline_defs_keeps_as_written_a_definition_that_loses_a_property_named_like_an_annotation(name: str):
    """A property named `title`, `$comment`, `examples` or `discriminator` isn't the annotation, so
    losing it makes the copy.

    Not a VCR test: a cassette matches on method and URI, not on the schema in the request body.
    """

    class _DropPropertyTransformer(InlineDefsJsonSchemaTransformer):
        def transform(self, schema: JsonSchema) -> JsonSchema:
            schema.get('properties', {}).pop(name, None)
            return schema

    ref: JsonSchema = {'$ref': '#/$defs/N'}
    node: JsonSchema = {'type': 'object', 'properties': {name: {'type': 'string'}, 's': ref}}
    schema: JsonSchema = {'type': 'object', 'properties': {'a': ref, 'b': {'not': ref}}, '$defs': {'N': node}}

    walked = _DropPropertyTransformer(schema).walk()

    assert walked['$defs']['root']['properties']['b'] == {'not': {'$ref': '#/$defs/N_as_written'}}
    assert name in walked['$defs']['N_as_written']['properties']


def test_inline_defs_keeps_the_other_keywords_of_a_ref_under_not_that_already_resolves():
    """A `$ref` with keywords beside it means both, so it stays rather than having them replace the definition's.

    Not a VCR test: a cassette matches on method and URI, not on the schema in the request body.
    """
    node: JsonSchema = {
        'type': 'object',
        'properties': {'a': {'type': 'integer', 'minimum': 0}, 'next': {'$ref': '#/$defs/Node'}},
        'required': ['a'],
    }
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'n': {'$ref': '#/$defs/Node'}, 'guard': {'not': {'$ref': '#/$defs/Node', 'required': ['b']}}},
        '$defs': {'Node': node},
    }

    walked = _DropMinimumTransformer(schema).walk()

    validator = validator_for(walked)(walked)
    assert validator.is_valid({'guard': {'a': 1}})
    assert validator.is_valid({'guard': {'b': 1}})
    assert not validator.is_valid({'guard': {'a': 1, 'b': 1}})


def test_inline_defs_as_written_name_does_not_decode_to_another_definition():
    """A `%` in the name of the as-written copy would let its `$ref` name a definition that is spelled decoded.

    Not a VCR test: a cassette matches on method and URI, not on the schema in the request body.
    """
    node: JsonSchema = {
        'type': 'object',
        'properties': {'n': {'type': 'integer', 'minimum': 0}, 'next': {'$ref': '#/$defs/N%20'}},
    }
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'n': {'$ref': '#/$defs/N%20'}, 'guard': {'not': {'$ref': '#/$defs/N%20'}}},
        '$defs': {'N%20': node, 'N _as_written': {'type': 'string'}},
    }

    walked = _DropMinimumTransformer(schema).walk()

    assert walked['$defs']['root']['properties']['guard'] == {'not': {'$ref': '#/$defs/N_20_as_written'}}
    assert walked['$defs']['N_20_as_written']['properties']['n'] == {'type': 'integer', 'minimum': 0}


def test_inline_defs_numbers_clashing_as_written_names_without_restarting_the_count():
    """Each name that clashes on the same base continues the count, past a numbered name the schema already uses.

    Not a VCR test: how often the walk looks a name up isn't visible in a request.
    """
    lookups: list[int] = []

    class Definitions(dict[str, 'JsonSchema | bool']):
        def __contains__(self, name: object) -> bool:
            lookups.append(1)
            return super().__contains__(name)

    def walk(count: int) -> JsonSchema:
        # Names that differ only in `%` and `_` share the base of their as-written name.
        names = [''.join(chars) for chars in islice(product('_%', repeat=8), count)]
        defs: dict[str, JsonSchema] = {
            name: {'type': 'object', 'properties': {'s': {'$ref': f'#/$defs/{name}'}, 'n': {'minimum': 0}}}
            for name in names
        }
        props: JsonSchema = {f'p{index}': {'$ref': f'#/$defs/{name}'} for index, name in enumerate(names)}
        props['guard'] = {'not': {'anyOf': [{'$ref': f'#/$defs/{name}'} for name in names]}}
        defs['_' * 8 + '_as_written_2'] = {'type': 'string'}
        transformer = _DropMinimumTransformer({'type': 'object', 'properties': props, '$defs': defs})
        transformer.defs = Definitions(transformer.defs)
        lookups.clear()
        return transformer.walk()

    walked = walk(3)
    base = '#/$defs/' + '_' * 8 + '_as_written'
    refs = [ref['$ref'] for ref in walked['$defs']['root']['properties']['guard']['not']['anyOf']]
    assert refs == [base, f'{base}_3', f'{base}_4']

    walk(40)
    few = len(lookups)
    walk(160)
    assert len(lookups) < 6 * few


def test_inline_defs_transform_can_read_the_input_definitions_from_self_schema():
    """While the walk runs, `self.schema` keeps the `$defs` of the schema it was given when no `$ref` dangles.

    Unit test: a transformer's view of `self.schema` while it walks isn't visible in a request.
    """

    class _IndexingTransformer(_DropMinimumTransformer):
        def transform(self, schema: JsonSchema) -> JsonSchema:
            assert 'Node' in self.schema['$defs']
            return super().transform(schema)

    class _CountingTransformer(_DropMinimumTransformer):
        def transform(self, schema: JsonSchema) -> JsonSchema:
            if schema.get('type') == 'object':
                schema['description'] = f'{len(self.schema.get("$defs", {}))} defs'
            return super().transform(schema)

    node: JsonSchema = {
        'type': 'object',
        'properties': {
            'n': {'type': 'integer', 'minimum': 0},
            'next': {'$ref': '#/$defs/Node'},
            'child': {'not': {'$ref': '#/$defs/Node'}},
        },
    }
    schema: JsonSchema = {'type': 'object', 'properties': {'root': {'$ref': '#/$defs/Node'}}, '$defs': {'Node': node}}

    counted = _CountingTransformer(deepcopy(schema), strict=True).walk()
    assert counted['$defs']['root']['description'] == counted['$defs']['Node']['description'] == '1 defs'

    indexed = _IndexingTransformer(deepcopy(schema), strict=True).walk()
    assert indexed['$defs']['Node']['properties']['child'] == {'not': {'$ref': '#/$defs/Node_as_written'}}


def test_inline_defs_second_pass_copies_do_not_grow_with_the_nesting_depth():
    """Telling whether `transform()` changed a node doesn't copy what is nested below it.

    Unit test: how many copies the walk makes isn't visible in a request.
    """
    copies: list[int] = []

    class Leaf:
        def __deepcopy__(self, memo: dict[int, object]) -> Leaf:
            copies.append(1)
            return Leaf()

    def count_copies(depth: int) -> int:
        nested: JsonSchema = {'type': 'string', 'default': Leaf()}
        for _ in range(depth):
            nested = {'type': 'object', 'additionalProperties': nested}
        node: JsonSchema = {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/Node'}}}
        refs: JsonSchema = {'node': {'$ref': '#/$defs/Node'}, 'guard': {'not': {'$ref': '#/$defs/Node'}}}
        copies.clear()
        InlineDefsJsonSchemaTransformer(
            {'type': 'object', 'properties': {'deep': nested, **refs}, '$defs': {'Node': node}}
        ).walk()
        return len(copies)

    assert count_copies(5) == count_copies(50)


def test_inline_defs_finding_the_definitions_that_lead_to_a_changed_one_grows_with_their_number(
    monkeypatch: pytest.MonkeyPatch,
):
    """A chain of definitions is followed once, not once per link.

    Unit test: how often the walk hashes a definition's name isn't visible in a request.
    """
    hashes: list[int] = []

    class Name(str):
        def __hash__(self) -> int:
            hashes.append(1)
            return str.__hash__(self)

    def counted_definition_key(ref: str, names: Container[str]) -> str:
        return Name(definition_key(ref, names))

    monkeypatch.setattr('pydantic_ai._json_schema.definition_key', counted_definition_key)

    def count_hashes(length: int) -> int:
        defs: dict[str, JsonSchema] = {
            'D0': {'type': 'object', 'properties': {'self': {'$ref': '#/$defs/D0'}, 'n': {'minimum': 0}}}
        }
        for index in range(1, length):
            refs = {'self': {'$ref': f'#/$defs/D{index}'}, 'previous': {'$ref': f'#/$defs/D{index - 1}'}}
            defs[f'D{index}'] = {'type': 'object', 'properties': refs}
        props: JsonSchema = {f'p{index}': {'$ref': f'#/$defs/D{index}'} for index in range(length)}
        hashes.clear()
        _DropMinimumTransformer(
            {'type': 'object', 'properties': {**props, 'guard': {'not': {'$ref': '#/$defs/D0'}}}, '$defs': defs}
        ).walk()
        return len(hashes)

    assert count_hashes(160) < 6 * count_hashes(40)


@pytest.mark.parametrize(('type_', 'keyword'), [('object', 'propertyNames'), ('array', 'contains')])
@pytest.mark.parametrize('value', [True, False])
def test_boolean_extra_subschemas_round_trip(type_: str, keyword: str, value: bool):
    """Pydantic does not emit these boolean schemas, so exercise the walker directly."""
    schema: JsonSchema = {'type': type_, keyword: value}
    assert InlineDefsJsonSchemaTransformer(schema).walk() == schema


def _recursive_node(*refs: str) -> JsonSchema:
    return {'type': 'object', 'properties': {f'p{index}': {'$ref': ref} for index, ref in enumerate(refs)}}


_PERCENT_REF = '#/$defs/X%20Y'
_PLAIN_REF = '#/$defs/X Y'
_PERCENT_NODE = _recursive_node(_PERCENT_REF)
_PLAIN_NODE = _recursive_node(_PLAIN_REF)


@pytest.mark.parametrize(
    'schema,expected',
    [
        pytest.param(
            {'$ref': _PERCENT_REF, '$defs': {'X Y': _PERCENT_NODE}},
            {'$ref': _PERCENT_REF, '$defs': {'X Y': _PERCENT_NODE, 'X%20Y': _PERCENT_NODE}},
            id='root',
        ),
        pytest.param(
            {'type': 'object', 'properties': {'a': {'$ref': _PERCENT_REF}}, '$defs': {'X Y': _PERCENT_NODE}},
            {
                '$ref': '#/$defs/root',
                '$defs': {
                    'X Y': _PERCENT_NODE,
                    'X%20Y': _PERCENT_NODE,
                    'root': {'type': 'object', 'properties': {'a': _PERCENT_NODE}},
                },
            },
            id='nested',
        ),
        pytest.param(
            {'$ref': _PERCENT_REF, '$defs': {'X Y': _recursive_node(_PERCENT_REF, _PLAIN_REF)}},
            {
                '$ref': _PERCENT_REF,
                '$defs': {
                    'X Y': _recursive_node(_PERCENT_REF, _PLAIN_REF),
                    'X%20Y': _recursive_node(_PERCENT_REF, _PLAIN_REF),
                },
            },
            id='two-spellings',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'a': {'$ref': _PERCENT_REF}, 'b': {'$ref': _PLAIN_REF}},
                '$defs': {'X Y': _PLAIN_NODE, 'X%20Y': _PERCENT_NODE},
            },
            {
                '$ref': '#/$defs/root',
                '$defs': {
                    'X Y': _PLAIN_NODE,
                    'X%20Y': _PERCENT_NODE,
                    'root': {'type': 'object', 'properties': {'a': _PERCENT_NODE, 'b': _PLAIN_NODE}},
                },
            },
            id='both-defined-unchanged',
        ),
        pytest.param(
            {'title': 'X%20Y', **_PERCENT_NODE, '$defs': {'X Y': _PERCENT_NODE}},
            {
                '$ref': '#/$defs/X%20Y_root',
                '$defs': {
                    'X Y': _PERCENT_NODE,
                    'X%20Y': _PERCENT_NODE,
                    'X%20Y_root': {'title': 'X%20Y', 'type': 'object', 'properties': {'p0': _PERCENT_NODE}},
                },
            },
            id='title-is-the-spelling',
        ),
        pytest.param(
            {'title': 'X%20Y', **_PLAIN_NODE, '$defs': {'X Y': _PLAIN_NODE}},
            {
                '$ref': '#/$defs/X%20Y',
                '$defs': {
                    'X Y': _PLAIN_NODE,
                    'X%20Y': {'title': 'X%20Y', 'type': 'object', 'properties': {'p0': _PLAIN_NODE}},
                },
            },
            id='title-without-a-percent-ref-unchanged',
        ),
        pytest.param(
            {'type': 'object', 'properties': {}, 'not': {'$ref': _PERCENT_REF}, '$defs': {'X Y': _PERCENT_NODE}},
            {
                '$ref': '#/$defs/root',
                '$defs': {
                    'X Y': _PERCENT_NODE,
                    'X%20Y': _PERCENT_NODE,
                    'root': {'type': 'object', 'properties': {}, 'not': _PERCENT_NODE},
                },
            },
            id='not-written-out-by-second-pass',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'a': {'$ref': _PLAIN_REF}},
                '$defs': {'X Y': {**_PLAIN_NODE, 'not': {'$ref': _PERCENT_REF}}},
            },
            {
                '$ref': '#/$defs/root',
                '$defs': {
                    'X Y': {**_PLAIN_NODE, 'not': {'$ref': _PERCENT_REF}},
                    'X%20Y': {**_PLAIN_NODE, 'not': {'$ref': _PERCENT_REF}},
                    'root': {
                        'type': 'object',
                        'properties': {'a': {**_PLAIN_NODE, 'not': {'$ref': _PERCENT_REF}}},
                    },
                },
            },
            id='not-inside-recursive-definition',
        ),
        pytest.param(
            {'$ref': '#/$defs/a%2Fb', '$defs': {'a/b': _recursive_node('#/$defs/a%2Fb')}},
            {
                '$ref': '#/$defs/a%2Fb',
                '$defs': {'a/b': _recursive_node('#/$defs/a%2Fb'), 'a%2Fb': _recursive_node('#/$defs/a%2Fb')},
            },
            id='encoded-slash',
        ),
        pytest.param(
            {
                '$ref': '#/$defs/100%2525',
                '$defs': {'100%25': _recursive_node('#/$defs/100%2525'), '100%': {'type': 'string'}},
            },
            {
                '$ref': '#/$defs/100%2525',
                '$defs': {
                    '100%25': _recursive_node('#/$defs/100%2525'),
                    '100%2525': _recursive_node('#/$defs/100%2525'),
                },
            },
            id='encoded-percent',
        ),
    ],
)
def test_inline_defs_percent_spelled_recursive_ref(schema: JsonSchema, expected: JsonSchema):
    """A `$ref` that stays is matched by providers as written, so its spelling has to name a definition.

    Not a VCR test: a cassette matches on method and URI, so only a direct walk pins the schema.
    """
    original = deepcopy(schema)
    transformer = InlineDefsJsonSchemaTransformer(schema)
    assert transformer.walk() == expected
    assert transformer.walk() == expected
    assert schema == original


def test_inline_defs_percent_spelling_copy_past_the_size_limit(monkeypatch: pytest.MonkeyPatch):
    """A copy that would pass `MAX_INLINED_SCHEMA_VALUES` is left out rather than raising.

    Not a VCR test: a cassette matches on method and URI, so only a direct walk pins the schema.
    """
    schema: JsonSchema = {'$ref': _PERCENT_REF, '$defs': {'X Y': _PERCENT_NODE}}
    # One inlining of the definition counts 6 values, and its copy another 6.
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', 11)
    assert InlineDefsJsonSchemaTransformer(schema).walk() == {'$ref': _PERCENT_REF, '$defs': {'X Y': _PERCENT_NODE}}


def test_inline_defs_percent_ref_left_in_place_never_binds_to_the_root(monkeypatch: pytest.MonkeyPatch):
    """When the definition can't be written out, a root titled with its name moves aside rather than being copied.

    Not a VCR test: a cassette matches on method and URI, so only a direct walk pins the schema.
    """
    recursive = {'type': 'object', 'properties': {'n': {'$ref': '#/$defs/N'}}}
    schema: JsonSchema = {
        'title': 'X Y',
        **recursive,
        'not': {'$ref': _PERCENT_REF},
        '$defs': {'X Y': {'enum': list(range(100))}, 'N': recursive},
    }
    # Room for the walk and for a copy of the root, not for writing out the definition under `not`.
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', 60)
    assert InlineDefsJsonSchemaTransformer(schema).walk() == {
        '$ref': '#/$defs/X Y_root',
        '$defs': {
            'N': recursive,
            'X Y_root': {
                'title': 'X Y',
                'type': 'object',
                'properties': {'n': recursive},
                'not': {'$ref': _PERCENT_REF},
            },
        },
    }


@pytest.mark.skipif(not provider_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize(
    'schema,expected',
    [
        pytest.param(
            {
                'type': 'object',
                'properties': {'a': {'$ref': '#/$defs/X%20Y'}},
                '$defs': {'X Y': {'type': 'object', 'properties': {'child': {'$ref': '#/$defs/X%20Y'}}}},
            },
            {
                '$ref': '#/$defs/root',
                '$defs': {
                    'X Y': {'type': 'object', 'properties': {'child': {'$ref': '#/$defs/X%20Y'}}},
                    'X%20Y': {'type': 'object', 'properties': {'child': {'$ref': '#/$defs/X%20Y'}}},
                    'root': {
                        'type': 'object',
                        'properties': {'a': {'type': 'object', 'properties': {'child': {'$ref': '#/$defs/X%20Y'}}}},
                    },
                },
            },
            id='percent-encoded-ref-names-a-definition',
        ),
        pytest.param(
            _recursive_schema(_nullable_object_with('#/$defs/root'), {'root': {'type': 'string'}}),
            _recursive_output(_nullable_object_with('#/$defs/root'), 'root_root'),
            id='root-leaves-a-dropped-definitions-name',
        ),
    ],
)
async def test_openrouter_recursive_ref_that_stays(
    allow_model_requests: None, request_capture: RequestCapture, schema: JsonSchema, expected: JsonSchema
) -> None:
    """A tool schema's `$ref` that stays is sent as written, and never binds to the root.

    A recursive definition stays under the `$ref`'s spelling. A definition the walk drops leaves the `$ref` naming
    nothing.

    Not a VCR test: the claim is about the outbound body.
    """

    def handler(_: httpx2.Request) -> httpx2.Response:
        completion = {
            'id': 'gen-1',
            'object': 'chat.completion',
            'created': 1704067200,
            'model': 'qwen/qwen3-coder',
            'provider': 'Qwen',
            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'Done.'}}],
        }
        return httpx2.Response(200, json=completion)

    def record() -> None:
        raise NotImplementedError

    async with AsyncOpenAI(
        api_key='test',
        base_url='https://openrouter.example/api/v1',
        max_retries=0,
        http_client=request_capture.http_client(transport=httpx2.MockTransport(handler)),
    ) as client:
        model = OpenRouterModel('qwen/qwen3-coder', provider=OpenRouterProvider(openai_client=client))
        tool = Tool.from_schema(record, name='record', description=None, json_schema=schema)
        await Agent(model, tools=[tool]).run('Record it.')

    assert request_capture.body('/chat/completions')['tools'] == [
        IsPartialDict(function=IsPartialDict(parameters=expected))
    ]


class _Cat(BaseModel):
    kind: Literal['cat']


class _Dog(BaseModel):
    kind: Literal['dog']


class _Feline(BaseModel):
    kind: Literal['house_cat']


class _Canine(BaseModel):
    kind: Literal['guard_dog']


class _PlainUnion(BaseModel):
    pet: Annotated[_Cat | _Dog, Field(discriminator='kind')]


class _RenamedTagsUnion(BaseModel):
    pet: Annotated[_Feline | _Canine, Field(discriminator='kind')]


def test_inline_defs_keeps_discriminator_mapping() -> None:
    """The entries stay although their definitions are inlined: each variant of these unions keeps its own `const` tag.

    Unit test: the claim is about the walker's output, and a cassette would only pin one provider's copy of it.
    """
    assert InlineDefsJsonSchemaTransformer(_PlainUnion.model_json_schema()).walk() == snapshot(
        {
            'properties': {
                'pet': {
                    'discriminator': {
                        'mapping': {'cat': '#/$defs/_Cat', 'dog': '#/$defs/_Dog'},
                        'propertyName': 'kind',
                    },
                    'oneOf': [
                        {
                            'properties': {'kind': {'const': 'cat', 'title': 'Kind', 'type': 'string'}},
                            'required': ['kind'],
                            'title': '_Cat',
                            'type': 'object',
                        },
                        {
                            'properties': {'kind': {'const': 'dog', 'title': 'Kind', 'type': 'string'}},
                            'required': ['kind'],
                            'title': '_Dog',
                            'type': 'object',
                        },
                    ],
                    'title': 'Pet',
                }
            },
            'required': ['pet'],
            'title': '_PlainUnion',
            'type': 'object',
        }
    )
    assert InlineDefsJsonSchemaTransformer(_RenamedTagsUnion.model_json_schema()).walk() == snapshot(
        {
            'properties': {
                'pet': {
                    'discriminator': {
                        'mapping': {'house_cat': '#/$defs/_Feline', 'guard_dog': '#/$defs/_Canine'},
                        'propertyName': 'kind',
                    },
                    'oneOf': [
                        {
                            'properties': {'kind': {'const': 'house_cat', 'title': 'Kind', 'type': 'string'}},
                            'required': ['kind'],
                            'title': '_Feline',
                            'type': 'object',
                        },
                        {
                            'properties': {'kind': {'const': 'guard_dog', 'title': 'Kind', 'type': 'string'}},
                            'required': ['kind'],
                            'title': '_Canine',
                            'type': 'object',
                        },
                    ],
                    'title': 'Pet',
                }
            },
            'required': ['pet'],
            'title': '_RenamedTagsUnion',
            'type': 'object',
        }
    )

"""`discriminator.mapping` entries that point into `$defs` once inlining has dropped the definition.

Not VCR tests: a cassette matches on method and URI, so only the schema itself or the outbound body pins it.
"""

from __future__ import annotations as _annotations

from copy import deepcopy
from typing import Annotated, Literal

import pytest
from dirty_equals import IsPartialDict
from pydantic import BaseModel, Field

from pydantic_ai import Agent, InlineDefsJsonSchemaTransformer, StructuredDict
from pydantic_ai._json_schema import JsonSchema
from pydantic_ai.models.test import TestModel

from ._inline_snapshot import snapshot
from .conftest import RequestCapture, try_import

with try_import() as openai_imports_successful:
    import httpx2
    from openai import AsyncOpenAI

    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.openrouter import OpenRouterProvider


class Cat(BaseModel):
    kind: Literal['cat']


class Dog(BaseModel):
    kind: Literal['dog']


Pet = Annotated[Cat | Dog, Field(discriminator='kind')]


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
async def test_tool_schema_sent_without_dangling_discriminator_mapping(
    allow_model_requests: None, request_capture: RequestCapture
) -> None:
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

    def record(pet: Pet) -> None:
        raise NotImplementedError

    async with AsyncOpenAI(
        api_key='test',
        base_url='https://openrouter.example/api/v1',
        max_retries=0,
        http_client=request_capture.http_client(transport=httpx2.MockTransport(handler)),
    ) as client:
        model = OpenRouterModel('qwen/qwen3-coder', provider=OpenRouterProvider(openai_client=client))
        await Agent(model, tools=[record]).run('Record it.')

    assert request_capture.body('/chat/completions')['tools'] == [
        IsPartialDict(
            function=IsPartialDict(
                parameters=snapshot(
                    {
                        'additionalProperties': False,
                        'properties': {
                            'pet': {
                                'discriminator': {'propertyName': 'kind'},
                                'oneOf': [
                                    {
                                        'properties': {'kind': {'const': 'cat', 'type': 'string'}},
                                        'required': ['kind'],
                                        'title': 'Cat',
                                        'type': 'object',
                                    },
                                    {
                                        'properties': {'kind': {'const': 'dog', 'type': 'string'}},
                                        'required': ['kind'],
                                        'title': 'Dog',
                                        'type': 'object',
                                    },
                                ],
                            }
                        },
                        'required': ['pet'],
                        'type': 'object',
                    }
                )
            )
        )
    ]


def test_structured_dict_without_dangling_discriminator_mapping() -> None:
    class Owner(BaseModel):
        pet: Pet

    output_type = StructuredDict(Owner.model_json_schema())
    schema = Agent(TestModel(), output_type=output_type).output_json_schema()

    assert schema['properties']['pet']['discriminator'] == {'propertyName': 'kind'}


_LEAF: JsonSchema = {'type': 'object', 'properties': {'kind': {'type': 'string'}}}


def _node(name: str) -> JsonSchema:
    """A recursive definition, which inlining keeps under `$defs`."""
    return {'type': 'object', 'properties': {'child': {'$ref': f'#/$defs/{name}'}}}


def _union(mapping: object) -> JsonSchema:
    return {'discriminator': {'propertyName': 'kind', 'mapping': mapping}}


def _object(**properties: JsonSchema) -> JsonSchema:
    return {'type': 'object', 'properties': properties}


def _walk(schema: JsonSchema) -> JsonSchema:
    original = deepcopy(schema)
    transformer = InlineDefsJsonSchemaTransformer(schema)
    walked = transformer.walk()
    assert transformer.walk() == walked
    assert schema == original
    return walked


def _mapping_of_u(walked: JsonSchema) -> object:
    root = walked['$defs'][walked['$ref'].removeprefix('#/$defs/')] if '$ref' in walked else walked
    return root['properties']['u']['discriminator'].get('mapping')


@pytest.mark.parametrize(
    'defs,mapping,expected',
    [
        pytest.param({'Cat': _LEAF}, {'cat': '#/$defs/Cat'}, None, id='inlined'),
        pytest.param({'a/b': _LEAF}, {'x': '#/$defs/a~1b'}, None, id='inlined-escaped'),
        pytest.param({'a b': _LEAF}, {'x': '#/$defs/a%20b'}, None, id='inlined-percent'),
        pytest.param({}, {'x': '#/$defs/Missing'}, None, id='never-defined'),
        pytest.param(
            {'Leaf': _LEAF, 'Node': _node('Node')},
            {'leaf': '#/$defs/Leaf', 'node': '#/$defs/Node'},
            {'node': '#/$defs/Node'},
            id='recursive-member-kept',
        ),
        pytest.param({'a/b': _node('a~1b')}, {'x': '#/$defs/a~1b'}, {'x': '#/$defs/a~1b'}, id='kept-escaped'),
        pytest.param({'a b': _node('a b')}, {'x': '#/$defs/a%20b'}, {'x': '#/$defs/a%20b'}, id='kept-percent'),
        pytest.param(
            {'Node': _node('Node')},
            {'deep': '#/$defs/Node/properties/child', 'gone': '#/$defs/Node/properties/missing'},
            {'deep': '#/$defs/Node/properties/child'},
            id='pointer-past-the-name',
        ),
        pytest.param(
            {'root': _LEAF, 'Node': _node('Node')},
            {'leaf': '#/$defs/root', 'node': '#/$defs/Node'},
            {'node': '#/$defs/Node'},
            id='member-named-as-the-root-key',
        ),
        pytest.param(
            {'Node': _node('Node')},
            {'x': '#/$defs/root', 'node': '#/$defs/Node'},
            {'node': '#/$defs/Node'},
            id='undefined-name-of-the-root-key',
        ),
        pytest.param(
            {'X%20Y': _LEAF, 'X Y': _node('X Y')},
            {'x': '#/$defs/X%20Y', 'node': '#/$defs/X Y'},
            {'node': '#/$defs/X Y'},
            id='inlined-name-that-decodes-to-a-kept-one',
        ),
        pytest.param(
            {'Cat': _LEAF},
            {'cat': 'Cat', 'url': 'https://example.com/Cat.json', 'pointer': '#/properties/u'},
            {'cat': 'Cat', 'url': 'https://example.com/Cat.json', 'pointer': '#/properties/u'},
            id='not-into-defs',
        ),
        pytest.param({}, {'n': 1, 'none': None}, {'n': 1, 'none': None}, id='values-not-strings'),
        pytest.param({}, ['#/$defs/Cat'], ['#/$defs/Cat'], id='mapping-not-a-dict'),
        pytest.param({}, {}, {}, id='empty-mapping'),
    ],
)
def test_mapping_entries(defs: dict[str, JsonSchema], mapping: object, expected: object) -> None:
    # A `$ref` to each recursive definition, which is what gets it kept.
    refs = {
        f'r{index}': definition['properties']['child']
        for index, definition in enumerate(defs.values())
        if 'child' in definition['properties']
    }

    walked = _walk({**_object(u=_union(mapping), **refs), '$defs': defs})

    assert _mapping_of_u(walked) == expected


def test_mapping_entry_named_as_the_root_title() -> None:
    schema: JsonSchema = {
        'title': 'Model',
        **_object(u=_union({'x': '#/$defs/Model', 'node': '#/$defs/Node'}), n={'$ref': '#/$defs/Node'}),
        '$defs': {'Model': _LEAF, 'Node': _node('Node')},
    }

    walked = _walk(schema)

    assert walked['$ref'] == '#/$defs/Model'
    assert _mapping_of_u(walked) == {'node': '#/$defs/Node'}


def test_mapping_entry_kept_when_the_root_is_a_recursive_definition() -> None:
    node = {**_object(child={'$ref': '#/$defs/Node'}), **_union({'node': '#/$defs/Node'})}

    walked = _walk({'$ref': '#/$defs/Node', '$defs': {'Node': node}})

    assert walked['$defs']['Node']['discriminator']['mapping'] == {'node': '#/$defs/Node'}


@pytest.mark.parametrize('discriminator', ['kind', None, ['kind'], {'propertyName': 'kind'}])
def test_odd_discriminator_unchanged(discriminator: object) -> None:
    schema: JsonSchema = _object(u={'discriminator': discriminator})

    assert _walk(schema) == schema


def test_property_and_data_named_discriminator_unchanged() -> None:
    lookalike = _union({'cat': '#/$defs/Cat'})
    schema: JsonSchema = _object(
        discriminator={'type': 'object', 'default': lookalike, 'examples': [lookalike]},
        mapping={'type': 'string'},
    )

    assert _walk(schema) == schema


def test_shared_union_cleaned_at_every_use() -> None:
    union = _union({'cat': '#/$defs/Cat'})
    schema: JsonSchema = {
        **_object(a=union, b=union, c={'$ref': '#/$defs/Owner'}),
        'not': {'discriminator': union['discriminator']},
        '$defs': {'Cat': _LEAF, 'Owner': _object(u=union)},
    }

    cleaned = {'discriminator': {'propertyName': 'kind'}}
    assert _walk(schema) == {**_object(a=cleaned, b=cleaned, c=_object(u=cleaned)), 'not': cleaned}


def test_mapping_entries_when_the_size_limit_leaves_refs_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second pass gives up, so the `$ref` under `not` dangles, and so would an entry for its definition."""
    schema: JsonSchema = {
        **_object(u=_union({'big': '#/$defs/Big', 'node': '#/$defs/Node'}), n={'$ref': '#/$defs/Node'}),
        'not': {'$ref': '#/$defs/Big'},
        '$defs': {'Big': {'enum': list(range(100))}, 'Node': _node('Node')},
    }
    monkeypatch.setattr('pydantic_ai._json_schema.MAX_INLINED_SCHEMA_VALUES', 60)

    walked = _walk(schema)

    assert walked['$defs']['root']['not'] == {'$ref': '#/$defs/Big'}
    assert _mapping_of_u(walked) == {'node': '#/$defs/Node'}


def test_mapping_entry_kept_for_a_definition_the_second_pass_adds() -> None:
    walked = _walk(
        {
            **_object(u=_union({'node': '#/$defs/Node'})),
            'not': {'$ref': '#/$defs/Node'},
            '$defs': {'Node': _node('Node')},
        }
    )

    assert _mapping_of_u(walked) == {'node': '#/$defs/Node'}

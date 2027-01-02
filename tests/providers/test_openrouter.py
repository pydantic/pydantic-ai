import re
from copy import deepcopy
from typing import Literal

import pytest
from pytest_mock import MockerFixture
from typing_extensions import TypeAliasType

from pydantic_ai._json_schema import JsonSchema
from pydantic_ai.agent import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles.amazon import amazon_model_profile
from pydantic_ai.profiles.anthropic import anthropic_model_profile
from pydantic_ai.profiles.cohere import cohere_model_profile
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.google import google_model_profile
from pydantic_ai.profiles.grok import grok_model_profile
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.mistral import mistral_model_profile
from pydantic_ai.profiles.moonshotai import moonshotai_model_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, openai_model_profile
from pydantic_ai.profiles.qwen import qwen_model_profile

from .._inline_snapshot import snapshot
from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    import openai

    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.openrouter import (
        OpenRouterProvider,
        _OpenRouterGoogleJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
        _OpenRouterInlineDefsJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )


pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='openai not installed'),
    pytest.mark.vcr,
]

Key = TypeAliasType('Key', str)


def test_openrouter_provider():
    provider = OpenRouterProvider(api_key='api-key')
    assert provider.name == 'openrouter'
    assert provider.base_url == 'https://openrouter.ai/api/v1'
    assert isinstance(provider.client, openai.AsyncOpenAI)
    assert provider.client.api_key == 'api-key'


def test_openrouter_provider_with_app_attribution():
    provider = OpenRouterProvider(api_key='api-key', app_url='test.com', app_title='test')
    assert provider.name == 'openrouter'
    assert provider.base_url == 'https://openrouter.ai/api/v1'
    assert isinstance(provider.client, openai.AsyncOpenAI)
    assert provider.client.api_key == 'api-key'
    assert provider.client.default_headers['X-Title'] == 'test'
    assert provider.client.default_headers['HTTP-Referer'] == 'test.com'


def test_openrouter_provider_app_attribution_from_env(env: TestEnv):
    """`app_url` and `app_title` fall back to the environment when omitted.

    Asserts the constructed client's `default_headers` rather than a recorded request, since the
    attribution headers are set once at client construction and a cassette match is not sensitive
    to them.
    """
    env.set('OPENROUTER_APP_URL', 'env.test.com')
    env.set('OPENROUTER_APP_TITLE', 'env test')

    provider = OpenRouterProvider(api_key='api-key')
    assert provider.client.default_headers['HTTP-Referer'] == 'env.test.com'
    assert provider.client.default_headers['X-Title'] == 'env test'


def test_openrouter_provider_app_attribution_skipped_for_prebuilt_client(env: TestEnv):
    """A prebuilt `openai_client` is reused as-is, so the environment fallbacks do not reach it.

    The overloads already stop a caller from passing `app_url`/`app_title` alongside `openai_client`,
    so the environment variables are the path that can silently go missing: they apply without the
    caller writing any attribution argument at all.
    """
    env.set('OPENROUTER_APP_URL', 'env.test.com')
    env.set('OPENROUTER_APP_TITLE', 'env test')

    client = openai.AsyncOpenAI(api_key='api-key', base_url='https://openrouter.ai/api/v1')
    provider = OpenRouterProvider(openai_client=client)

    assert provider.client is client
    assert 'HTTP-Referer' not in provider.client.default_headers
    assert 'X-Title' not in provider.client.default_headers


def test_openrouter_provider_need_api_key(env: TestEnv) -> None:
    env.remove('OPENROUTER_API_KEY')
    with pytest.raises(
        UserError,
        match=re.escape(
            'Set the `OPENROUTER_API_KEY` environment variable or pass it via `OpenRouterProvider(api_key=...)`'
            ' to use the OpenRouter provider.'
        ),
    ):
        OpenRouterProvider()


def test_openrouter_pass_openai_client() -> None:
    openai_client = openai.AsyncOpenAI(api_key='api-key')
    provider = OpenRouterProvider(openai_client=openai_client)
    assert provider.client == openai_client


async def test_openrouter_with_google_model(allow_model_requests: None, openrouter_api_key: str) -> None:
    provider = OpenRouterProvider(api_key=openrouter_api_key)
    model = OpenRouterModel('google/gemini-2.0-flash-exp:free', provider=provider)
    agent = Agent(model, instructions='Be helpful.')
    response = await agent.run('Tell me a joke.')
    assert response.output == snapshot("""\
Why don't scientists trust atoms? \n\

Because they make up everything!
""")


def test_openrouter_provider_model_profile(mocker: MockerFixture):
    provider = OpenRouterProvider(api_key='api-key')

    ns = 'pydantic_ai.providers.openrouter'
    google_model_profile_mock = mocker.patch(f'{ns}.google_model_profile', wraps=google_model_profile)
    openai_model_profile_mock = mocker.patch(f'{ns}.openai_model_profile', wraps=openai_model_profile)
    anthropic_model_profile_mock = mocker.patch(f'{ns}.anthropic_model_profile', wraps=anthropic_model_profile)
    mistral_model_profile_mock = mocker.patch(f'{ns}.mistral_model_profile', wraps=mistral_model_profile)
    qwen_model_profile_mock = mocker.patch(f'{ns}.qwen_model_profile', wraps=qwen_model_profile)
    grok_model_profile_mock = mocker.patch(f'{ns}.grok_model_profile', wraps=grok_model_profile)
    cohere_model_profile_mock = mocker.patch(f'{ns}.cohere_model_profile', wraps=cohere_model_profile)
    amazon_model_profile_mock = mocker.patch(f'{ns}.amazon_model_profile', wraps=amazon_model_profile)
    deepseek_model_profile_mock = mocker.patch(f'{ns}.deepseek_model_profile', wraps=deepseek_model_profile)
    meta_model_profile_mock = mocker.patch(f'{ns}.meta_model_profile', wraps=meta_model_profile)
    moonshotai_model_profile_mock = mocker.patch(f'{ns}.moonshotai_model_profile', wraps=moonshotai_model_profile)

    google_profile = provider.model_profile('google/gemini-2.5-pro-preview')
    google_model_profile_mock.assert_called_with('gemini-2.5-pro-preview')
    assert google_profile is not None
    assert google_profile.get('json_schema_transformer', None) == _OpenRouterGoogleJsonSchemaTransformer

    google_profile = provider.model_profile('google/gemma-3n-e4b-it:free')
    google_model_profile_mock.assert_called_with('gemma-3n-e4b-it')
    assert google_profile is not None
    assert google_profile.get('json_schema_transformer', None) == _OpenRouterGoogleJsonSchemaTransformer

    openai_profile = provider.model_profile('openai/o1-mini')
    openai_model_profile_mock.assert_called_with('o1-mini')
    assert openai_profile is not None
    assert openai_profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer
    # OpenRouter only accepts the older `max_tokens` field, never `max_completion_tokens` — even for OpenAI
    # models, whose own profile defaults the flag to `True`; the merge must not clobber OpenRouter's `False`.
    assert openai_profile.get('openai_chat_supports_max_completion_tokens', True) is False

    anthropic_profile = provider.model_profile('anthropic/claude-3.5-sonnet')
    anthropic_model_profile_mock.assert_called_with('claude-3-5-sonnet')
    assert anthropic_profile is not None
    assert anthropic_profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer

    anthropic_profile = provider.model_profile('anthropic/claude-sonnet-4.5')
    anthropic_model_profile_mock.assert_called_with('claude-sonnet-4-5')
    assert anthropic_profile is not None
    assert anthropic_profile.get('supports_json_schema_output', False) is True

    anthropic_profile = provider.model_profile('anthropic/claude-haiku-4.5:free')
    anthropic_model_profile_mock.assert_called_with('claude-haiku-4-5')
    assert anthropic_profile is not None
    assert anthropic_profile.get('supports_json_schema_output', False) is True

    anthropic_profile = provider.model_profile('anthropic/claude-sonnet-5.5')
    anthropic_model_profile_mock.assert_called_with('claude-sonnet-5-5')
    assert anthropic_profile is not None
    assert anthropic_profile.get('thinking_always_enabled', False) is True

    mistral_profile = provider.model_profile('mistralai/mistral-large-2407')
    mistral_model_profile_mock.assert_called_with('mistral-large-2407')
    assert mistral_profile is not None
    assert mistral_profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer

    qwen_profile = provider.model_profile('qwen/qwen-2.5-coder-32b')
    qwen_model_profile_mock.assert_called_with('qwen-2.5-coder-32b')
    assert qwen_profile is not None
    assert qwen_profile.get('json_schema_transformer', None) == _OpenRouterInlineDefsJsonSchemaTransformer

    grok_profile = provider.model_profile('x-ai/grok-3')
    grok_model_profile_mock.assert_called_with('grok-3')
    assert grok_profile is not None
    assert grok_profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer

    cohere_profile = provider.model_profile('cohere/command-a')
    cohere_model_profile_mock.assert_called_with('command-a')
    assert cohere_profile is not None
    assert cohere_profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer

    amazon_profile = provider.model_profile('amazon/titan-text-express-v1')
    amazon_model_profile_mock.assert_called_with('titan-text-express-v1')
    assert amazon_profile is not None
    assert amazon_profile.get('json_schema_transformer', None) == _OpenRouterInlineDefsJsonSchemaTransformer

    deepseek_profile = provider.model_profile('deepseek/deepseek-r1')
    deepseek_model_profile_mock.assert_called_with('deepseek-r1')
    assert deepseek_profile is not None
    assert deepseek_profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer

    meta_profile = provider.model_profile('meta-llama/llama-4-maverick')
    meta_model_profile_mock.assert_called_with('llama-4-maverick')
    assert meta_profile is not None
    assert meta_profile.get('json_schema_transformer', None) == _OpenRouterInlineDefsJsonSchemaTransformer

    moonshotai_profile = provider.model_profile('moonshotai/kimi-k2')
    moonshotai_model_profile_mock.assert_called_with('kimi-k2')
    assert moonshotai_profile is not None
    assert moonshotai_profile.get('ignore_streamed_leading_whitespace', False) is True
    assert moonshotai_profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer

    unknown_profile = provider.model_profile('unknown/model')
    assert unknown_profile is not None
    assert unknown_profile.get('json_schema_transformer', None) == OpenAIJsonSchemaTransformer


@pytest.mark.parametrize(
    ('model_name', 'expected_flags'),
    [
        # Anthropic: full cache support, TTL, tool-definition caching, dynamic-instruction split, 4-breakpoint cap.
        (
            'anthropic/claude-sonnet-4.6',
            {
                'openrouter_supports_cache_control': True,
                'openrouter_supports_cache_ttl': True,
                'openrouter_supports_tool_cache': True,
                'openrouter_supports_dynamic_instruction_cache': True,
                'openrouter_max_cache_points': 4,
            },
        ),
        # Google: cache_control only — no TTL, no tool caching, no dynamic-instruction split, no cap.
        (
            'google/gemini-2.5-flash',
            {
                'openrouter_supports_cache_control': True,
                'openrouter_supports_cache_ttl': False,
                'openrouter_supports_tool_cache': False,
                'openrouter_supports_dynamic_instruction_cache': False,
                'openrouter_max_cache_points': None,
            },
        ),
        # OpenAI before GPT-5.6: no cache support at all.
        (
            'openai/gpt-5-mini',
            {
                'openrouter_supports_cache_control': False,
                'openrouter_supports_cache_ttl': False,
                'openrouter_supports_tool_cache': False,
                'openrouter_supports_dynamic_instruction_cache': False,
                'openrouter_max_cache_points': None,
            },
        ),
        # OpenAI GPT-5.6 and newer: `cache_control` only, which OpenRouter turns into a `prompt_cache_breakpoint`.
        (
            'openai/gpt-5.6-sol',
            {
                'openrouter_supports_cache_control': True,
                'openrouter_supports_cache_ttl': False,
                'openrouter_supports_tool_cache': False,
                'openrouter_supports_dynamic_instruction_cache': False,
                'openrouter_max_cache_points': 4,
            },
        ),
        # `~provider` latest-alias models resolve to the same downstream cache capabilities.
        (
            '~anthropic/claude-sonnet-latest',
            {
                'openrouter_supports_cache_control': True,
                'openrouter_supports_cache_ttl': True,
                'openrouter_supports_tool_cache': True,
                'openrouter_supports_dynamic_instruction_cache': True,
                'openrouter_max_cache_points': 4,
            },
        ),
        (
            '~google/gemini-pro-latest',
            {
                'openrouter_supports_cache_control': True,
                'openrouter_supports_cache_ttl': False,
                'openrouter_supports_tool_cache': False,
                'openrouter_supports_dynamic_instruction_cache': False,
                'openrouter_max_cache_points': None,
            },
        ),
    ],
)
def test_openrouter_model_profile_cache_capabilities(model_name: str, expected_flags: dict[str, object]) -> None:
    """Cache capability flags come from the downstream provider and, for OpenAI routes, the upstream model profile's `openai_supports_prompt_cache_breakpoints`."""
    provider = OpenRouterProvider(api_key='api-key')
    profile = provider.model_profile(model_name)
    assert profile is not None

    actual = {flag: value for flag, value in profile.items() if flag in expected_flags}
    assert actual == expected_flags


@pytest.mark.parametrize(
    ('model_name', 'expected'),
    [
        # Anthropic rejects a forced `tool_choice` while thinking is enabled; OpenRouter swallows that
        # incompatibility by dropping `reasoning`, so the gateway marks the combination unsupported.
        ('anthropic/claude-sonnet-4.6', False),
        ('~anthropic/claude-sonnet-latest', False),
        # Qwen3.8 Flash returns a 400 for a forced `tool_choice` while reasoning.
        ('qwen/qwen3.8-flash', False),
        # Other downstream providers honor `reasoning` alongside a forced `tool_choice`.
        ('google/gemini-2.5-flash', True),
        ('openai/gpt-5-mini', True),
        ('unknown/model', True),
        # Routes outside the table keep the default. Muse Spark 1.3 and Qwen3.8 2.4T are also served by hosts that
        # accept forcing while reasoning. GLM-5.3 accepts `'required'` while reasoning but rejects a named function,
        # which this flag can't express.
        ('meta/muse-spark-1.3', True),
        ('qwen/qwen3.8-2.4t-a95b', True),
        ('qwen/qwen3.8-27b', True),
        ('z-ai/glm-5.3', True),
    ],
)
def test_openrouter_model_profile_forced_tool_choice_with_thinking(model_name: str, expected: bool) -> None:
    """Forced-`tool_choice`-with-thinking support is derived from the downstream provider."""
    provider = OpenRouterProvider(api_key='api-key')
    profile = provider.model_profile(model_name)
    assert profile is not None
    assert profile.get('supports_forced_tool_choice_with_thinking') is expected


@pytest.mark.parametrize(('model_name', 'expected'), [('qwen/qwen3.8-flash', True), ('qwen/qwen3.8-27b', None)])
def test_openrouter_model_profile_on_routes_that_reject_forcing_while_reasoning(
    model_name: str, expected: bool | None
) -> None:
    """Qwen3.8 Flash reasons unless told not to, so a request without a thinking setting counts as reasoning."""
    profile = OpenRouterProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('thinking_enabled_by_default') is expected


def test_openrouter_model_profile_requires_provider_prefix() -> None:
    provider = OpenRouterProvider(api_key='api-key')
    with pytest.raises(UserError, match=re.escape("e.g. 'openai/gpt-4o', not 'gpt-4o'")):
        provider.model_profile('gpt-4o')


@pytest.mark.parametrize(
    ('schema', 'expected'),
    [
        ({'const': None}, {'type': 'null'}),
        ({'const': None, 'type': 'null'}, {'type': 'null'}),
        ({'const': None, 'type': ['string', 'null']}, {'type': 'null'}),
        ({'const': None, 'type': 'string'}, {'type': 'string'}),
        ({'anyOf': [{'type': 'string'}, {'const': None}]}, {'type': 'string', 'nullable': True}),
    ],
)
def test_openrouter_google_const_null(schema: JsonSchema, expected: JsonSchema):
    """Not a VCR test: cassettes match on method and URI, so a recording wouldn't check the declared schema."""
    assert _OpenRouterGoogleJsonSchemaTransformer(schema).walk() == expected


def test_openrouter_google_json_schema_transformer():
    """Test _OpenRouterGoogleJsonSchemaTransformer covers all transformation cases."""
    schema = {
        '$schema': 'http://json-schema.org/draft-07/schema#',
        'title': 'TestSchema',
        'type': 'object',
        'properties': {
            'status': {'const': 'active'},
            'category': {'oneOf': [{'type': 'string'}, {'type': 'integer'}]},
            'email': {'type': 'string', 'format': 'email', 'description': 'User email'},
            'date': {'type': 'string', 'format': 'date'},
        },
    }

    transformer = _OpenRouterGoogleJsonSchemaTransformer(schema)
    result = transformer.walk()

    # const -> enum conversion
    assert result['properties']['status'] == {'enum': ['active'], 'type': 'string'}

    # oneOf -> anyOf conversion
    assert 'anyOf' in result['properties']['category']
    assert 'oneOf' not in result['properties']['category']

    # format -> description with existing description
    assert result['properties']['email']['description'] == 'User email (format: email)'
    assert 'format' not in result['properties']['email']

    # format -> description without existing description
    assert result['properties']['date']['description'] == 'Format: date'
    assert 'format' not in result['properties']['date']

    # Removed fields
    assert '$schema' not in result
    assert 'title' not in result


@pytest.mark.parametrize('definition', [True, False])
def test_openrouter_google_boolean_defs(definition: bool):
    """The legacy inliner keeps false rejecting when the reference has a sibling `not`."""
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'x': {'$ref': '#/$defs/X', 'not': {'type': 'string'}}},
        '$defs': {'X': definition},
    }
    original = deepcopy(schema)
    assert _OpenRouterGoogleJsonSchemaTransformer(schema).walk() == {
        'type': 'object',
        'properties': {'x': {'not': {'type': 'string'} if definition else {}}},
    }
    assert schema == original


def test_openrouter_google_resolves_property_names_ref_through_tool_preparation():
    """The OpenRouter Google transformer drops `$defs`, so the `$ref` under `propertyNames` must be inlined too.

    A `propertyNames` without a `$ref` is left as written. A recording can't check either: cassettes match on
    method and URI, not the request body.
    """

    def accept_values(values: dict[Key, int], labels: dict[Literal['a', 'b'], int]) -> str:
        return 'accepted'  # pragma: no cover

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.function_tools[0].parameters_json_schema == snapshot(
            {
                'additionalProperties': False,
                'properties': {
                    'values': {
                        'additionalProperties': {'type': 'integer'},
                        'propertyNames': {'type': 'string'},
                        'type': 'object',
                    },
                    'labels': {
                        'additionalProperties': {'type': 'integer'},
                        'propertyNames': {'enum': ['a', 'b']},
                        'type': 'object',
                    },
                },
                'required': ['values', 'labels'],
                'type': 'object',
            }
        )
        return ModelResponse(parts=[TextPart('done')])

    profile = OpenRouterProvider(api_key='api-key').model_profile('google/gemini-2.5-flash')
    agent = Agent(FunctionModel(model_function, profile=profile), tools=[accept_values])
    assert agent.run_sync('accept').output == 'done'


def test_openrouter_google_resolves_contains_ref():
    """The OpenRouter Google transformer inlines a `$ref` under `contains` and leaves a `contains` without one as written.

    Pydantic never emits `contains`, so the schema is written by hand. A recording can't check this: cassettes
    match on method and URI, not the request body.
    """
    schema: JsonSchema = {
        'type': 'object',
        'properties': {
            'positives': {'type': 'array', 'items': {'type': 'integer'}, 'contains': {'$ref': '#/$defs/Positive'}},
            'threes': {'type': 'array', 'items': {'type': 'integer'}, 'contains': {'const': 3}},
        },
        '$defs': {'Positive': {'type': 'integer', 'minimum': 1}},
    }
    assert _OpenRouterGoogleJsonSchemaTransformer(schema).walk() == snapshot(
        {
            'type': 'object',
            'properties': {
                'positives': {
                    'type': 'array',
                    'items': {'type': 'integer'},
                    'contains': {'type': 'integer', 'minimum': 1},
                },
                'threes': {'type': 'array', 'items': {'type': 'integer'}, 'contains': {'const': 3}},
            },
        }
    )


@pytest.mark.parametrize(
    'model_name',
    [
        'anthropic/claude-opus-5.6',
        'anthropic/claude-sonnet-5.5',
        'anthropic/claude-sonnet-5.6',
        'google/gemini-3.5-flash',
        'google/gemini-3.5-flash-lite',
        'google/gemini-3.6-flash',
        'google/gemini-3.7-flash',
        'google/gemini-3.8-flash',
        'google/gemini-4-argon',
        'moonshotai/kimi-k2.7-code',
        'moonshotai/kimi-k2-thinking',
        'openai/gpt-5.2-codex',
        'openai/gpt-oss-120b',
        'openai/gpt-oss-20b',
        'openai/gpt-oss-safeguard-20b',
        'qwen/qwen3.8-max-prime',
        'qwen/qwen3.8-max-0902',
        'qwen/qwen3.8-2.4t-a95b',
        'qwen/qwen3-vl-30b-a3b-thinking',
        'qwen/qwen3-next-80b-a3b-thinking',
        'qwen/qwen3-235b-a22b-thinking-2507',
        'x-ai/grok-4.20-multi-agent',
        'x-ai/grok-build-0.1',
        'z-ai/glm-5.3',
        'z-ai/glm-5.3-flash',
        'google/gemini-3.5-flash:batch',
        'aion-labs/aion-2.0',
        'aion-labs/aion-3.0-mini',
        'aion-labs/aion-3.5',
        'liquid/lfm-2.5-2.6b',
        'liquid/lfm-2.5-2.6b:free',
        'liquid/lfm-2.5-24b-a2b',
        'meta/muse-glimmer-30b',
        'meta/muse-spark-1.1',
        'meta/muse-spark-1.2-contributor',
        'meta/muse-spark-1.3',
        'meta/muse-spark-open',
        'meta/muse-wonder',
        'minimax/minimax-m2.5',
        'minimax/minimax-m2.7',
        'minimax/minimax-m3.1-flash',
        'mistralai/mistral-large-4-0',
        'openai/gpt-6.1-terra-pro',
        'perplexity/sonar-deep-research',
        'perplexity/sonar-pro-search',
        'perplexity/sonar-reasoning-pro',
        'recursive/flint-v1.0:free',
        'reflection/beam-1.0-501b-a23b',
        'rekaai/reka-flash-3',
        'sakana/fugu-max',
        'sakana/fugu-ultra',
        'sakana/fugu-ultra-v2',
        'stepfun/step-3.5-flash',
        'stepfun/step-3.7-flash',
        'stepfun/step-5-preview',
        '~anthropic/claude-fable-latest',
        '~anthropic/claude-opus-latest',
        '~anthropic/claude-sonnet-latest',
        '~google/gemini-flash-latest',
        '~openai/gpt-astra-latest',
        '~openai/gpt-sol-latest',
        '~x-ai/grok-latest',
        '~z-ai/glm-latest',
        '~z-ai/glm-flash-latest',
    ],
)
def test_openrouter_mandatory_reasoning_routes_are_always_on(model_name: str):
    """OpenRouter rejects `effort='none'` on these routes, which its model list marks `reasoning.mandatory`."""
    profile = OpenRouterProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('thinking_always_enabled', False) is True
    # Every route accepted `minimal` live, except Sonar Deep Research, which wasn't probed, and the
    # Claude 5.6 routes, whose lowest effort OpenRouter lists as `low`.
    expected_floor = (
        'low'
        if model_name == 'perplexity/sonar-deep-research'
        or model_name.endswith(('claude-opus-5.6', 'claude-sonnet-5.6'))
        else 'minimal'
    )
    assert profile.get('openrouter_lowest_reasoning_effort') == expected_floor


@pytest.mark.parametrize(
    'model_name',
    [
        'anthropic/claude-sonnet-5',
        '~anthropic/claude-haiku-latest',
        'minimax/minimax-m1',
        'minimax/minimax-m2-her',
        'minimax/minimax-m3',
        '~openai/gpt-luna-latest',
        'google/gemini-3.1-flash-lite',
        'moonshotai/kimi-k3',
        'openai/gpt-5.4',
        'qwen/qwen3.8-27b',
        'x-ai/grok-4.20',
        'z-ai/glm-5.2',
    ],
)
def test_openrouter_optional_reasoning_routes_are_not_always_on(model_name: str):
    profile = OpenRouterProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('thinking_always_enabled', False) is False


@pytest.mark.parametrize(
    ('model_name', 'supports_json_schema_output'),
    [
        ('moonshotai/kimi-k3', True),
        ('moonshotai/kimi-k3.1-pro', True),
        ('moonshotai/kimi-k2.6', False),
    ],
)
def test_openrouter_kimi_json_schema_output(model_name: str, supports_json_schema_output: bool):
    """Only the recorded Kimi K3 routes take `NativeOutput`; `test_openrouter_kimi_native_output` records them.

    A unit test because the flag-off side is a pre-request guard, which no recording reaches.
    """
    profile = OpenRouterProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('supports_json_schema_output', False) is supports_json_schema_output

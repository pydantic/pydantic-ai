from __future__ import annotations

from datetime import timedelta
from typing import Literal, assert_never

import pytest
from genai_prices.data_snapshot import get_snapshot
from inline_snapshot import snapshot
from pytest_mock import MockerFixture

from pydantic_ai import Agent, ModelSettings, UserError
from pydantic_ai.models import infer_model, infer_model_profile
from pydantic_ai.native_tools import ComputerTool
from pydantic_ai.profiles import DEFAULT_PROFILE
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer
from pydantic_ai.providers import infer_provider_class
from pydantic_ai.providers.gateway import gateway_provider

from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    from openai import AsyncBedrockOpenAI

    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.models.bedrock_mantle import BedrockMantleChatModel, BedrockMantleResponsesModel
    from pydantic_ai.providers.bedrock import BedrockProvider
    from pydantic_ai.providers.bedrock_mantle import BedrockMantleProvider
    from pydantic_ai.providers.openai import OpenAIProvider


pytestmark = [pytest.mark.skipif(not imports_successful(), reason='bedrock not installed')]

# These tests inspect local provider configuration and routing without making HTTP requests, so VCR cannot cover them.


@pytest.fixture(autouse=True)
def bedrock_credentials(env: TestEnv) -> None:
    env.set('AWS_BEARER_TOKEN_BEDROCK', 'test-api-key')
    env.set('AWS_DEFAULT_REGION', 'us-east-1')


def test_bedrock_mantle_uses_bedrock_mantle_provider() -> None:
    assert infer_provider_class('bedrock-mantle') is BedrockMantleProvider

    provider = BedrockMantleProvider()
    assert provider.name == 'bedrock-mantle'
    assert provider.base_url == 'https://bedrock-mantle.us-east-1.api.aws/openai/v1/'


def test_bedrock_mantle_endpoint_families() -> None:
    provider = BedrockMantleProvider()

    openai_responses = provider._client_for_interface('openai-responses')  # pyright: ignore[reportPrivateUsage]
    responses = provider._client_for_interface('responses')  # pyright: ignore[reportPrivateUsage]
    chat = provider._client_for_interface('chat')  # pyright: ignore[reportPrivateUsage]

    assert isinstance(openai_responses, AsyncBedrockOpenAI)
    # `openai-responses` (GPT-5.x) is served at `/openai/v1` and is the provider's default client.
    assert openai_responses is provider.client
    assert str(openai_responses.base_url) == 'https://bedrock-mantle.us-east-1.api.aws/openai/v1/'
    # GPT-OSS Responses and Chat share the one `/v1` client.
    assert responses is chat
    assert str(responses.base_url) == 'https://bedrock-mantle.us-east-1.api.aws/v1/'
    # The two clients are distinct instances but share transport (and auth) via `with_options`.
    assert openai_responses is not responses
    assert openai_responses._client is responses._client  # pyright: ignore[reportPrivateUsage]


def test_bedrock_mantle_custom_base_url() -> None:
    # A custom `base_url` is normalized to its origin, so both endpoint families still route correctly.
    provider = BedrockMantleProvider(base_url='https://example.com/bedrock/v1')

    assert (
        str(provider._client_for_interface('openai-responses').base_url)  # pyright: ignore[reportPrivateUsage]
        == 'https://example.com/bedrock/openai/v1/'
    )
    assert str(provider._client_for_interface('responses').base_url) == 'https://example.com/bedrock/v1/'  # pyright: ignore[reportPrivateUsage]
    assert str(provider._client_for_interface('chat').base_url) == 'https://example.com/bedrock/v1/'  # pyright: ignore[reportPrivateUsage]

    # A base_url without a recognized `/openai/v1` or `/v1` suffix (e.g. a bare proxy origin) is used as
    # the origin as-is, with both endpoint families derived from it.
    proxy = BedrockMantleProvider(base_url='https://proxy.internal/mantle')
    assert (
        str(proxy._client_for_interface('openai-responses').base_url)  # pyright: ignore[reportPrivateUsage]
        == 'https://proxy.internal/mantle/openai/v1/'
    )
    assert str(proxy._client_for_interface('responses').base_url) == 'https://proxy.internal/mantle/v1/'  # pyright: ignore[reportPrivateUsage]


def test_bedrock_mantle_injected_client() -> None:
    client = AsyncBedrockOpenAI(api_key='test-api-key', aws_region='us-west-2')
    provider = BedrockMantleProvider(openai_client=client)

    # Both endpoint families are derived from the injected client's origin (sharing its transport + auth),
    # so routing works even when the user supplies their own client.
    assert (
        str(provider._client_for_interface('openai-responses').base_url)  # pyright: ignore[reportPrivateUsage]
        == 'https://bedrock-mantle.us-west-2.api.aws/openai/v1/'
    )
    assert (
        str(provider._client_for_interface('responses').base_url)  # pyright: ignore[reportPrivateUsage]
        == 'https://bedrock-mantle.us-west-2.api.aws/v1/'
    )
    assert provider._client_for_interface('openai-responses')._client is client._client  # pyright: ignore[reportPrivateUsage]


def test_bedrock_mantle_model_uses_interface_client() -> None:
    # Each model class routes to the provider client for its interface, so requests hit the right endpoint.
    provider = BedrockMantleProvider()
    responses_model = BedrockMantleResponsesModel('openai.gpt-5.6-luna', provider=provider)
    gpt_oss_model = BedrockMantleResponsesModel('openai.gpt-oss-120b', provider=provider)
    chat_model = BedrockMantleChatModel('openai.gpt-oss-safeguard-20b', provider=provider)

    assert responses_model.client is provider._client_for_interface('openai-responses')  # pyright: ignore[reportPrivateUsage]
    assert gpt_oss_model.client is provider._client_for_interface('responses')  # pyright: ignore[reportPrivateUsage]
    assert chat_model.client is provider._client_for_interface('chat')  # pyright: ignore[reportPrivateUsage]
    assert responses_model.client is not gpt_oss_model.client
    assert gpt_oss_model.client is chat_model.client


def test_bedrock_mantle_requires_region_or_base_url(env: TestEnv) -> None:
    env.remove('AWS_DEFAULT_REGION')
    env.remove('AWS_REGION')
    with pytest.raises(UserError, match='region'):
        BedrockMantleProvider()


async def test_bedrock_mantle_provider_reopens_http_client() -> None:
    provider = BedrockMantleProvider()
    model = BedrockMantleResponsesModel('openai.gpt-5.6-luna', provider=provider)
    first_http_client = model.client._client  # pyright: ignore[reportPrivateUsage]

    async with model:
        pass
    assert first_http_client.is_closed

    async with model:
        assert model.client._client is not first_http_client  # pyright: ignore[reportPrivateUsage]
        assert not model.client._client.is_closed  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ('model_id', 'model_interface', 'base_url'),
    [
        (
            'bedrock-mantle:openai.gpt-5.6-luna',
            'responses',
            'https://bedrock-mantle.us-east-1.api.aws/openai/v1/',
        ),
        (
            'bedrock-mantle:openai.gpt-oss-120b',
            'responses',
            'https://bedrock-mantle.us-east-1.api.aws/v1/',
        ),
        (
            'bedrock-mantle:openai.gpt-oss-safeguard-20b',
            'chat',
            'https://bedrock-mantle.us-east-1.api.aws/v1/',
        ),
        (
            'bedrock:openai.gpt-oss-120b',
            'converse',
            'https://bedrock-runtime.us-east-1.amazonaws.com',
        ),
    ],
)
def test_bedrock_mantle_infer_model(
    model_id: str,
    model_interface: Literal['responses', 'chat', 'converse'],
    base_url: str,
) -> None:
    # Providers are inferred from the bearer token + region set by the `bedrock_credentials` fixture.
    model = infer_model(model_id)
    if model_interface == 'responses':
        assert isinstance(model, BedrockMantleResponsesModel)
    elif model_interface == 'chat':
        assert isinstance(model, BedrockMantleChatModel)
    elif model_interface == 'converse':
        assert isinstance(model, BedrockConverseModel)
    else:
        assert_never(model_interface)
    assert (model.model_name, model.base_url) == (model_id.partition(':')[2], base_url)


def test_bedrock_mantle_requires_bedrock_mantle_provider() -> None:
    openai_provider = OpenAIProvider(api_key='test-api-key')
    with pytest.raises(UserError, match='require a `BedrockMantleProvider`'):
        infer_model('bedrock-mantle:openai.gpt-5.6-luna', lambda _: openai_provider)


def test_bedrock_mantle_rejects_non_openai_model() -> None:
    with pytest.raises(UserError, match='not an OpenAI model'):
        infer_model('bedrock-mantle:anthropic.claude-sonnet-5', lambda _: BedrockMantleProvider())


def test_bedrock_mantle_model_rejects_wrong_endpoint_family() -> None:
    # Constructing the wrong model class for a model's endpoint family would misroute the request, so
    # it's rejected at construction with a pointer to the right class.
    with pytest.raises(UserError, match='Chat Completions API'):
        BedrockMantleResponsesModel('openai.gpt-oss-safeguard-20b')
    with pytest.raises(UserError, match='Responses API'):
        BedrockMantleChatModel('openai.gpt-5.6-luna')


def test_bedrock_converse_rejects_proprietary_openai() -> None:
    # Proprietary GPT models Converse doesn't serve (GPT-5.4, GPT-5.5, GPT-5.6 Cyber — and future GPT
    # generations until verified on Converse) are flagged by the profile (`bedrock_supported_on_converse=False`)
    # and `BedrockConverseModel` raises at construction with a pointer to `BedrockMantleProvider`.
    # Exact names, not a prefix: GPT-5.6 Sol/Luna/Terra, GPT-6 Sol/Luna/Astra, GPT-6.1 Sol/Terra, GPT-6.2 Sol/Astra,
    # and GPT-6.3 Astra are served on Converse; `gpt-5.6-cyber` is not.
    for model_name in (
        'openai.gpt-5.6-cyber',
        'openai.gpt-5.4',
        'openai.gpt-5.5',
    ):
        assert BedrockProvider.model_profile(model_name) == snapshot(
            {'bedrock_supported_on_converse': False, 'supports_video_input': False}
        )
        with pytest.raises(UserError, match='BedrockMantleProvider'):
            infer_model(f'bedrock:{model_name}')
    # The open-weight GPT-OSS family remains available on Converse.
    assert isinstance(infer_model('bedrock:openai.gpt-oss-120b'), BedrockConverseModel)
    assert isinstance(infer_model('bedrock:openai.gpt-oss-safeguard-20b'), BedrockConverseModel)


def test_bedrock_converse_accepts_gpt_5_6_and_gpt_6_models() -> None:
    # AWS serves GPT-5.6 Sol/Luna/Terra (#7793), GPT-6 Sol/Luna/Astra, GPT-6.1 Sol/Terra, GPT-6.2 Sol/Astra, and
    # GPT-6.3 Astra on the Converse API (see `test_bedrock_openai_converse` and
    # `test_gateway_bedrock_openai_converse`): unlike every other proprietary GPT model, they construct on
    # `BedrockConverseModel`. Converse rejects their sampling settings and takes their reasoning effort in the
    # Responses API shape; GPT-6 Astra, GPT-6.1 Sol, GPT-6.2 Sol/Astra, and GPT-6.3 Astra can't turn reasoning off.
    # Bedrock documents a 30-minute prompt-cache TTL for all of them. Forcing tool use regressed GPT-5.6 Terra,
    # GPT-5.6 Luna and GPT-6 Luna in live runs, so only the other eight force it.
    for base_name in (
        'gpt-5.6-sol',
        'gpt-5.6-luna',
        'gpt-5.6-terra',
        'gpt-6-sol',
        'gpt-6-luna',
        'gpt-6-astra',
        'gpt-6.1-sol',
        'gpt-6.1-terra',
        'gpt-6.2-sol',
        'gpt-6.2-astra',
        'gpt-6.3-astra',
    ):
        assert BedrockProvider.model_profile(f'openai.{base_name}') == {
            'bedrock_supports_tool_choice': base_name not in ('gpt-5.6-terra', 'gpt-5.6-luna', 'gpt-6-luna'),
            'bedrock_disallows_sampling_settings': True,
            'bedrock_supports_stop_sequences': False,
            'bedrock_thinking_variant': 'openai_responses',
            'supports_thinking': True,
            'thinking_always_enabled': base_name
            in ('gpt-6-astra', 'gpt-6.1-sol', 'gpt-6.2-sol', 'gpt-6.2-astra', 'gpt-6.3-astra'),
            # Converse rejects their `document` blocks and an `image` inside a `toolResult`.
            'bedrock_supported_media_kinds_in_tool_returns': frozenset(),
            'supports_document_input': False,
            # Converse takes video only on Nova.
            'supports_video_input': False,
            'default_cache_retention': timedelta(minutes=30),
            # Converse has no mid-conversation system role; GPT-6.1 Sol's `<system>` blocks are sealed.
            **({'needs_sealed_system_blocks': True} if base_name == 'gpt-6.1-sol' else {}),
        }
        model = BedrockConverseModel(f'us.openai.{base_name}', provider=BedrockProvider(region_name='us-west-2'))
        assert {
            'supports_json_schema_output': model.profile.get('supports_json_schema_output', False),
            'supports_thinking': model.profile.get('supports_thinking', False),
            'bedrock_thinking_variant': model.profile.get('bedrock_thinking_variant'),
        } == snapshot(
            {
                'supports_json_schema_output': False,
                'supports_thinking': True,
                'bedrock_thinking_variant': 'openai_responses',
            }
        )
    assert isinstance(infer_model('bedrock:openai.gpt-5.6-luna'), BedrockConverseModel)
    # GPT-6.1 Sol is served under both Converse routing prefixes.
    assert isinstance(infer_model('bedrock:global.openai.gpt-6.1-sol'), BedrockConverseModel)
    BedrockConverseModel('global.openai.gpt-6.1-sol', provider=BedrockProvider(region_name='us-west-2'))
    assert isinstance(infer_model('bedrock:global.openai.gpt-6.1-terra'), BedrockConverseModel)
    BedrockConverseModel('global.openai.gpt-6.1-terra', provider=BedrockProvider(region_name='us-west-2'))
    # GPT-6.2 Sol and Astra are served under both Converse routing prefixes.
    assert isinstance(infer_model('bedrock:global.openai.gpt-6.2-sol'), BedrockConverseModel)
    BedrockConverseModel('global.openai.gpt-6.2-sol', provider=BedrockProvider(region_name='us-west-2'))
    assert isinstance(infer_model('bedrock:global.openai.gpt-6.2-astra'), BedrockConverseModel)
    BedrockConverseModel('global.openai.gpt-6.2-astra', provider=BedrockProvider(region_name='us-west-2'))
    # GPT-6.3 Astra too.
    assert isinstance(infer_model('bedrock:global.openai.gpt-6.3-astra'), BedrockConverseModel)
    BedrockConverseModel('global.openai.gpt-6.3-astra', provider=BedrockProvider(region_name='us-west-2'))


@pytest.mark.parametrize(
    'model_name',
    [
        'us.openai.gpt-6.1-sol',
        'us.openai.gpt-6.1-terra',
        'us.openai.gpt-6.2-sol',
        'us.openai.gpt-6.2-astra',
        'us.openai.gpt-6.3-astra',
    ],
)
async def test_bedrock_converse_gpt_6_1_and_6_2_drop_sampling_settings(
    allow_model_requests: None, mocker: MockerFixture, model_name: str
) -> None:
    model = BedrockConverseModel(model_name, provider=BedrockProvider(region_name='us-west-2'))
    agent = Agent(model=model, model_settings=ModelSettings(temperature=1.0, top_p=0.9))

    mock_converse = mocker.patch.object(model.client, 'converse')
    mock_converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hello'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
        'ResponseMetadata': {'HTTPStatusCode': 200},
    }

    with pytest.warns(UserWarning, match='Sampling parameters'):
        await agent.run('What is the capital of France?')

    inference_config = mock_converse.call_args.kwargs.get('inferenceConfig', {})
    assert 'temperature' not in inference_config
    assert 'topP' not in inference_config


def test_bedrock_converse_gpt_5_6_inference_id_forms() -> None:
    # AWS lists eight GPT-5.6 cross-region inference-profile IDs for Converse: Sol supports US and
    # global routing, while Luna and Terra additionally support India routing.
    model_names = (
        'us.openai.gpt-5.6-sol',
        'global.openai.gpt-5.6-sol',
        'us.openai.gpt-5.6-luna',
        'in.openai.gpt-5.6-luna',
        'global.openai.gpt-5.6-luna',
        'us.openai.gpt-5.6-terra',
        'in.openai.gpt-5.6-terra',
        'global.openai.gpt-5.6-terra',
    )
    for model_name in model_names:
        BedrockConverseModel(model_name, provider=BedrockProvider(region_name='us-west-2'))

    # India normalization must still route unsupported proprietary models through the OpenAI profile gate.
    assert BedrockProvider.model_profile('in.openai.gpt-5.6-cyber') == snapshot(
        {'bedrock_supported_on_converse': False, 'supports_video_input': False}
    )
    with pytest.raises(UserError, match='BedrockMantleProvider'):
        BedrockConverseModel('in.openai.gpt-5.6-cyber', provider=BedrockProvider(region_name='ap-south-1'))


def test_gateway_bedrock_remains_on_converse() -> None:
    provider = gateway_provider('bedrock', api_key='test-api-key', base_url='https://gateway.pydantic.dev/proxy')
    model = infer_model('gateway/bedrock:openai.gpt-oss-120b', lambda _: provider)

    assert isinstance(model, BedrockConverseModel)
    assert model.base_url == 'https://gateway.pydantic.dev/proxy/bedrock'


def test_bedrock_mantle_profiles() -> None:
    # #6517: the vendor `openai.` prefix is stripped, so the OpenAI profile is resolved correctly and
    # GPT-5.6 keeps its real capabilities (phase / reasoning / image output).
    profile = infer_model_profile('bedrock-mantle:openai.gpt-5.6-luna')
    context_window = profile.pop('context_window')
    assert profile == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': False,
            'supports_thinking': True,
            'thinking_always_enabled': False,
            'openai_system_prompt_role': None,
            'openai_chat_supports_web_search': False,
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'thinking_enabled_by_default': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_responses_supports_reasoning_mode': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_supports_phase': True,
            'openai_supports_prompt_cache_breakpoints': True,
            'bedrock_mantle_interface': 'openai-responses',
            'openai_supports_minimal_reasoning_effort': False,
            'openai_responses_compact_supports_conversation_fields': False,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'tool_call_ids_are_response_scoped': True,
            'supported_native_tools': frozenset({ComputerTool}),
            'supports_inline_system_prompts': True,
        }
    )
    # Compare against a direct genai-prices query so the test doesn't pin a data value.
    _, model_info = get_snapshot().find_provider_model(
        'openai.gpt-5.6-luna', provider=None, provider_id='bedrock-mantle', provider_api_url=None
    )
    assert context_window == model_info.context_window
    # Every GPT-5.x model on Mantle's `/openai/v1` Responses endpoint resets tool-call IDs across
    # separate responses (verified live on 5.5 and 5.6), so response-scoping keys on the interface,
    # not the model version.
    assert infer_model_profile('bedrock-mantle:openai.gpt-5.4').get('tool_call_ids_are_response_scoped') is True
    assert infer_model_profile('bedrock-mantle:openai.gpt-5.5').get('tool_call_ids_are_response_scoped') is True
    # GPT-OSS on `/v1/responses` keeps globally-unique IDs, so it is not response-scoped.
    assert (
        infer_model_profile('bedrock-mantle:openai.gpt-oss-120b').get('tool_call_ids_are_response_scoped', False)
        is False
    )
    assert infer_model_profile('bedrock-mantle:openai.gpt-oss-120b').get('bedrock_mantle_interface') == 'responses'
    # `gpt-oss-120b` on `/v1/responses` answers as if a mid-conversation `system` message weren't there, so it
    # gets the `<system>` rendering; GPT-5.x keeps the native message.
    assert (
        infer_model_profile('bedrock-mantle:openai.gpt-oss-120b').get('supports_inline_system_prompts', False) is False
    )
    assert infer_model_profile('bedrock-mantle:openai.gpt-oss-120b').get('supported_native_tools') == frozenset()
    # GPT-5.2 is on the Responses interface but OpenAI doesn't offer it the computer tool.
    assert infer_model_profile('bedrock-mantle:openai.gpt-5.2').get('supported_native_tools') == frozenset()
    assert infer_model_profile('bedrock-mantle:openai.gpt-oss-safeguard-20b').get('bedrock_mantle_interface') == 'chat'
    # Non-OpenAI and unknown models fall back to the default profile (best-effort).
    assert infer_model_profile('bedrock-mantle:anthropic.claude-sonnet-5') == DEFAULT_PROFILE
    assert infer_model_profile('bedrock-mantle:amazon.nova-2-lite-v1:0') == DEFAULT_PROFILE

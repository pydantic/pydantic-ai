import pytest

from pydantic_ai.models import infer_model_profile
from pydantic_ai.models.cloudflare_clairic import CloudflareClairicModel
from pydantic_ai.models.cloudflare_decisions import CloudflareDecisionsModel
from pydantic_ai.profiles.cloudflare import (
    cloudflare_clairic_model_profile,
    cloudflare_decisions_model_profile,
    cloudflare_model_profile,
)
from pydantic_ai.profiles.decision import DecisionModelProfile
from pydantic_ai.providers.cloudflare import CloudflareProvider


@pytest.mark.parametrize(
    ('model_name', 'context_window'),
    [('@cf/cloudflare/clef', 65_536), ('@cf/cloudflare/clef-flash', 24_576)],
)
def test_model_profile(model_name: str, context_window: int):
    profile = cloudflare_decisions_model_profile(model_name)
    assert profile.get('context_window') == context_window
    assert profile.get('decision_max_choice_options') == 255
    assert profile.get('decision_max_score_levels') == 10
    assert profile.get('supports_tools') is True
    assert profile.get('supports_text_output') is False
    assert profile.get('supports_audio_input') is False
    provider = CloudflareProvider(api_key='test-token', account_id='test-account')
    model_profile = CloudflareDecisionsModel(model_name, provider=provider).profile
    assert {key: model_profile.get(key) for key in profile} == profile
    assert infer_model_profile(f'cloudflare-decisions:{model_name}') == profile
    # `cloudflare:` builds a chat model, so a Clef ID there gets the chat profile of the endpoint it calls.
    chat_profile = CloudflareProvider.model_profile(model_name)
    assert chat_profile is not None and 'decision_max_choice_options' not in chat_profile


def test_unknown_model():
    profile = cloudflare_model_profile('@cf/unknown/model')
    assert profile is not None
    assert profile.get('supports_tools') is False
    assert profile.get('supports_image_input') is False
    assert profile.get('supports_document_input') is False
    assert profile.get('supports_audio_file_input') is False
    assert profile.get('supports_video_input') is False


@pytest.mark.parametrize(
    ('model_name', 'vision', 'tools', 'native_output'),
    [
        ('@cf/meta/llama-4-scout-17b-16e-instruct', True, True, True),
        ('@cf/openai/gpt-oss-20b', False, False, False),
        ('@cf/example/new-model', False, False, False),
    ],
)
def test_chat_profiles(model_name: str, vision: bool, tools: bool, native_output: bool):
    profile = cloudflare_model_profile(model_name)
    assert profile is not None
    assert profile.get('supports_image_input') is vision
    assert profile.get('supports_tools') is tools
    assert profile.get('supports_json_schema_output') is native_output
    assert profile.get('openai_supports_strict_tool_definition') is False


async def test_profile_overrides():
    async with CloudflareProvider(api_key='token', account_id='account') as provider:
        profile = DecisionModelProfile(context_window=4096, decision_max_choice_options=4)
        model = CloudflareDecisionsModel('@cf/cloudflare/clef-flash', provider=provider, profile=profile)
        assert model.profile.get('context_window') == 4096
        assert model.profile.get('decision_max_choice_options') == 4
        assert model.profile.get('decision_max_score_levels') == 10
        assert model.profile.get('supports_text_output') is False
        assert model.profile.get('supports_inline_system_prompts') is True
        assert model.supports_image_input is True
        assert model.max_images == 4
        assert model.max_questions == 64


def test_explicit_future_decision_model():
    provider = CloudflareProvider(api_key='token', account_id='account')
    model = CloudflareDecisionsModel('@cf/cloudflare/clef-future', provider=provider)
    assert model.profile.get('supports_tools') is True
    assert model.profile.get('supports_text_output') is False
    inferred = infer_model_profile('cloudflare-decisions:@cf/cloudflare/clef-future')
    assert inferred.get('supports_tools') is True
    assert inferred.get('supports_text_output') is False
    for profile in (model.profile, inferred):
        # The chat branch of the provider profile must not leak in: its schema transformer drops the `title`
        # a decision route is labeled by, and its special-token route rewrites text the model judges.
        assert profile.get('json_schema_transformer') is None
        assert profile.get('may_tokenize_special_tokens_in_content') is not True


@pytest.mark.parametrize('model_name', ['@cf/cloudflare/clairic', '@cf/cloudflare/clairic-flash'])
def test_clairic_profile(model_name: str):
    profile = cloudflare_clairic_model_profile(model_name)
    assert profile.get('context_window') == 65_536
    assert profile.get('default_structured_output_mode') == 'native'
    assert profile.get('supports_json_schema_output') is True
    assert profile.get('supports_tools') is False
    assert profile.get('supports_text_output') is False
    assert profile.get('supports_image_input') is True
    assert profile.get('supports_document_input') is True
    assert profile.get('supported_document_media_types') == {'application/pdf'}
    assert profile.get('supported_image_media_types') == {'image/png', 'image/jpeg', 'image/webp'}
    assert profile.get('supports_inline_system_prompts') is True
    assert infer_model_profile(f'cloudflare-clairic:{model_name}') == profile
    provider = CloudflareProvider(api_key='test-token', account_id='test-account')
    model_profile = CloudflareClairicModel(model_name, provider=provider).profile
    assert {key: model_profile.get(key) for key in profile} == profile
    # `cloudflare:` builds a chat model, so a Clairic ID there gets the chat profile of the endpoint it calls.
    chat_profile = CloudflareProvider.model_profile(model_name)
    assert chat_profile is not None and chat_profile.get('supports_text_output') is not False


async def test_clairic_profile_overrides():
    async with CloudflareProvider(api_key='token', account_id='account') as provider:
        model = CloudflareClairicModel(provider=provider, profile={'context_window': 4096})
        assert model.profile.get('context_window') == 4096
        assert model.profile.get('supports_json_schema_output') is True
        assert model.profile.get('supports_tools') is False

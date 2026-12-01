"""Tests for Mistral model profile detection.

Adjustable reasoning lives on `MistralProvider`, not the shared `mistral_model_profile`: the
OpenAI-compatible providers that reuse the shared profile must keep ignoring `thinking` instead
of sending effort values Mistral rejects.
"""

from __future__ import annotations as _annotations

import pytest

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer
    from pydantic_ai.profiles.mistral import mistral_model_profile
    from pydantic_ai.providers.mistral import MistralProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='mistral not installed'),
]


@pytest.mark.parametrize(
    'model_name',
    [
        'mistral-small-latest',
        'mistral-small-2603',
        'mistral-medium-latest',
        'mistral-medium',
        'mistral-medium-3',
        'mistral-medium-3-5',
        'mistral-medium-3.5',
        'mistral-medium-2604',
    ],
)
def test_adjustable_reasoning_models(model_name: str):
    """Adjustable-reasoning ids: the native provider advertises thinking, opt-in via `reasoning_effort`."""
    profile = MistralProvider.model_profile(model_name)
    assert profile.get('supports_thinking') is True
    assert profile.get('thinking_always_enabled') is False
    assert 'mistral_reasoning_efforts' not in profile


@pytest.mark.parametrize('model_name', ['mistral-large-4', 'mistral-large-4-0', 'mistral-large-latest'])
def test_large_4_models(model_name: str):
    """Large 4 accepts `'low'`/`'medium'`/`'high'` and rejects `'none'`, so it can't turn reasoning off."""
    profile = MistralProvider.model_profile(model_name)
    assert profile.get('supports_thinking') is True
    assert profile.get('thinking_always_enabled') is True
    assert profile.get('mistral_reasoning_efforts') == frozenset({'low', 'medium', 'high'})


@pytest.mark.parametrize(
    'model_name', ['zai-glm-5-3', 'zai-glm-5-3-flash', 'zai-glm-5', 'zai-glm-latest', 'glm-5-latest']
)
def test_glm_5_3_models(model_name: str):
    """GLM-5.3 accepts `'low'`/`'high'` and rejects `'none'`, so it can't turn reasoning off.

    It also accepts `'max'`, which the pinned `mistralai` can't send. Only the native provider says so: the shared
    profile is also used by other providers that serve GLM-5.3, where these efforts weren't checked.
    A unit test: a profile resolves without a request; `test_thinking_wire_contract.py` records each id against the API.
    """
    profile = MistralProvider.model_profile(model_name)
    assert profile.get('supports_thinking') is True
    assert profile.get('thinking_always_enabled') is True
    assert profile.get('mistral_reasoning_efforts') == frozenset({'low', 'high'})
    assert not mistral_model_profile(model_name).get('supports_thinking')


def test_deepseek_v4_1_flash():
    """DeepSeek V4.1 Flash on Mistral reasons only when asked to, and accepts `'none'` to keep it off.

    It also accepts `'max'`, which the pinned `mistralai` can't send.
    A unit test: a profile resolves without a request; `test_thinking_wire_contract.py` records this id against the API.
    """
    profile = MistralProvider.model_profile('deepseek-v4-1-flash-1017')
    assert profile.get('supports_thinking') is True
    assert not profile.get('thinking_always_enabled')
    assert not profile.get('thinking_enabled_by_default')
    assert profile.get('mistral_reasoning_efforts') == frozenset({'none', 'low', 'high', 'xhigh'})
    assert not mistral_model_profile('deepseek-v4-1-flash-1017').get('supports_thinking')


def test_adjustable_reasoning_not_on_shared_profile():
    """The shared profile must NOT advertise thinking for adjustable ids (see module docstring)."""
    assert not mistral_model_profile('mistral-small-latest').get('supports_thinking')
    assert MistralProvider.model_profile('mistral-small-latest').get('supports_thinking') is True


@pytest.mark.parametrize(
    'model_name',
    [
        'magistral-latest',
        'magistral-medium-latest',
        'magistral-small-latest',
    ],
)
def test_magistral_models(model_name: str):
    """Magistral models have thinking always enabled."""
    profile = mistral_model_profile(model_name)
    assert profile.get('supports_thinking') is True
    assert profile.get('thinking_always_enabled') is True


_NON_REASONING_MODELS = [
    'mistral-large-2512',
    'codestral-latest',
    'mistral-moderation-latest',
    'devstral-medium-latest',
    'voxtral-small-latest',
    # older snapshots that predate adjustable reasoning
    'mistral-small-2506',
    'mistral-medium-2505',
    'mistral-medium-2508',
    # exact-match must not over-match adjacent names
    'mistral-small-2603-preview',
    'mistral-medium-3-50',
    'mistral-large-4-preview',
]


@pytest.mark.parametrize('model_name', _NON_REASONING_MODELS)
def test_non_thinking_models(model_name: str):
    """Models without adjustable reasoning don't advertise thinking, so `thinking` is stripped upstream."""
    profile = mistral_model_profile(model_name)
    assert not profile.get('supports_thinking')


@pytest.mark.parametrize('model_name', _NON_REASONING_MODELS)
def test_non_thinking_models_native_provider(model_name: str):
    """The native provider must not advertise thinking for these ids either; catches allowlist widening."""
    profile = MistralProvider.model_profile(model_name)
    assert not profile.get('supports_thinking')


@pytest.mark.parametrize(
    'model_name', ['mistral-small-latest', 'magistral-medium-latest', 'devstral-latest', 'voxtral-small-latest']
)
def test_tool_call_id_length(model_name: str):
    """Every Mistral model gets the 9-alphanumeric tool call ID constraint, on the shared profile and the native provider."""
    assert mistral_model_profile(model_name).get('tool_call_id_length') == 9
    assert MistralProvider.model_profile(model_name).get('tool_call_id_length') == 9


@pytest.mark.parametrize('model_name', ['zai-glm-5-3', 'zai-glm-5', 'zai-glm-latest', 'glm-5-latest'])
def test_zai_glm_5_3_inlines_defs_for_tool_schemas(model_name: str):
    """GLM-5.3 nested tool schemas must not use `$defs` references, under its alias ids on Mistral's API too.

    A unit test: a profile resolves without a request; `test_mistral_glm_5_3_alias_gets_nested_tool_args_as_objects`
    records one alias against the API.
    """
    assert mistral_model_profile(model_name).get('json_schema_transformer') == InlineDefsJsonSchemaTransformer
    assert MistralProvider.model_profile(model_name).get('json_schema_transformer') == InlineDefsJsonSchemaTransformer


_TEXT_ONLY_MODELS = [
    'codestral-latest',
    'codestral-2508',
    'mistral-code-latest',
    'mistral-code-fim-latest',
    'voxtral-small-latest',
    'voxtral-small-2507',
    'zai-glm-5-3',
    'zai-glm-5',
    'zai-glm-latest',
    'glm-5-latest',
    'zai-glm-5-2',
    'glm-5-2',
]


@pytest.mark.parametrize('model_name', _TEXT_ONLY_MODELS)
def test_text_only_models_take_no_images(model_name: str):
    """Mistral's API rejects images on these models, so a tool-returned image becomes a note instead of a 400.

    Only the native provider says so: the shared profile is also used by other providers that serve some of
    these models, where the rejection wasn't checked.
    A unit test: a profile resolves without a request; `test_mistral_text_only_model_gets_a_note_for_a_tool_image`
    records one of these models against the API.
    """
    assert MistralProvider.model_profile(model_name).get('supports_image_input') is False
    assert 'supports_image_input' not in mistral_model_profile(model_name)


@pytest.mark.parametrize(
    'model_name',
    [
        'zai-glm-5-3-flash',
        'deepseek-v4-1-flash-1017',
        'mistral-small-latest',
        'mistral-large-latest',
        'ministral-8b-latest',
        'magistral-medium-latest',
    ],
)
def test_vision_models_take_images(model_name: str):
    """Models that read images on Mistral's API, GLM-5.3 Flash included, keep the default.

    A unit test: a profile resolves without a request; `test_mistral_tool_result_tags_name_the_rewritten_tool_call_id`
    records one of these models against the API.
    """
    assert 'supports_image_input' not in MistralProvider.model_profile(model_name)

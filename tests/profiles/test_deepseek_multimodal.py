"""DeepSeek model profiles report text-only multimodal input flags."""

from __future__ import annotations

import pytest

from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.providers.deepseek import DeepSeekProvider


@pytest.mark.parametrize('model_name', ['deepseek-chat', 'deepseek-reasoner', 'deepseek-v4-flash', 'deepseek-r1'])
def test_deepseek_profile_disables_unsupported_multimodal_inputs(model_name: str) -> None:
    profile = deepseek_model_profile(model_name)
    assert profile is not None
    assert profile.get('supports_image_input') is False
    assert profile.get('supports_document_input') is False
    assert profile.get('supports_audio_file_input') is False
    assert profile.get('supports_video_input') is False


def test_deepseek_provider_profile_disables_unsupported_multimodal_inputs() -> None:
    profile = DeepSeekProvider.model_profile('deepseek-chat')
    assert profile is not None
    assert profile.get('supports_image_input') is False
    assert profile.get('supports_document_input') is False
    assert profile.get('supports_audio_file_input') is False
    assert profile.get('supports_video_input') is False

from __future__ import annotations

from dataclasses import fields
from typing import ClassVar

import pytest

from pydantic_ai import UnsupportedSettingWarning
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.native_tools import AbstractNativeTool, WebSearchTool
from pydantic_ai.profiles import ModelProfile, ToolAdditionMode, ToolDeferralMode
from pydantic_ai.settings import ModelSettingName


class _CapabilityModel(TestModel):
    supported_tool_deferral_modes: ClassVar[frozenset[ToolDeferralMode]] = frozenset({'standalone'})
    supported_tool_addition_modes: ClassVar[frozenset[ToolAdditionMode]] = frozenset({'by_reference'})
    compaction_retains_standing_prompt: ClassVar[bool] = True
    unsupported_settings: ClassVar[frozenset[ModelSettingName]] = frozenset({'seed', 'presence_penalty'})

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        return frozenset({WebSearchTool})

    def _unsupported_settings(self) -> frozenset[str]:
        return self.unsupported_settings | frozenset({'stop_sequences'})


def test_wrapper_forwards_model_capabilities():
    inner = _CapabilityModel(
        profile=ModelProfile(
            tool_deferral_mode='standalone',
            tool_addition_mode='by_reference',
        )
    )
    direct = WrapperModel(inner)
    limited = ConcurrencyLimitedModel(inner, limiter=1)
    nested = WrapperModel(limited)

    for wrapper in (direct, limited, nested):
        assert wrapper.tool_deferral_mode == 'standalone'
        assert wrapper.tool_addition_mode == 'by_reference'
        assert wrapper.supported_tool_deferral_modes == frozenset({'standalone'})
        assert wrapper.supported_tool_addition_modes == frozenset({'by_reference'})
        assert wrapper.compaction_retains_standing_prompt is True
        assert wrapper.unsupported_settings == frozenset({'seed', 'presence_penalty'})
        assert wrapper._unsupported_settings() == frozenset(  # pyright: ignore[reportPrivateUsage]
            {'seed', 'presence_penalty', 'stop_sequences'}
        )
        assert wrapper.supported_native_tools() == frozenset({WebSearchTool})


def test_wrapper_class_level_defaults():
    assert [f.name for f in fields(WrapperModel)] == ['wrapped']
    for cls in (WrapperModel, ConcurrencyLimitedModel):
        assert cls.supported_tool_deferral_modes == Model.supported_tool_deferral_modes
        assert cls.supported_tool_addition_modes == Model.supported_tool_addition_modes
        assert cls.compaction_retains_standing_prompt == Model.compaction_retains_standing_prompt
        assert cls.unsupported_settings == Model.unsupported_settings
        assert cls.supported_native_tools() == Model.supported_native_tools()


def test_wrapper_warns_for_wrapped_unsupported_settings():
    wrapper = ConcurrencyLimitedModel(_CapabilityModel(), limiter=1)

    with pytest.warns(UnsupportedSettingWarning, match='stop_sequences'):
        wrapper._warn_unsupported_settings(  # pyright: ignore[reportPrivateUsage]
            {'stop_sequences': ['END']},
            ModelRequestParameters(),
        )

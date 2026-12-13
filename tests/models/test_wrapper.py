from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from types import MethodType
from typing import ClassVar

import pytest

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.native_tools import AbstractNativeTool, CodeExecutionTool, WebSearchTool
from pydantic_ai.profiles import ModelProfile, ToolAdditionMode, ToolDeferralMode
from pydantic_ai.settings import ModelSettingName, ModelSettings


class CapabilityModel(Model):
    supported_tool_deferral_modes: ClassVar[frozenset[ToolDeferralMode]] = frozenset({'standalone'})
    supported_tool_addition_modes: ClassVar[frozenset[ToolAdditionMode]] = frozenset({'by_reference'})
    unsupported_settings: ClassVar[frozenset[ModelSettingName]] = frozenset({'seed', 'presence_penalty'})
    compaction_retains_standing_prompt = True

    @property
    def model_name(self) -> str:
        return 'capability-model'

    @property
    def system(self) -> str:
        return 'test'

    def _unsupported_settings(self) -> frozenset[str]:
        return (self.unsupported_settings - {'presence_penalty'}) | {'frequency_penalty'}

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        return frozenset({WebSearchTool, CodeExecutionTool})

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        raise NotImplementedError


class PropertyModeModel(CapabilityModel):
    @property
    def tool_deferral_mode(self) -> ToolDeferralMode:
        return 'with_tool_search'

    @property
    def tool_addition_mode(self) -> ToolAdditionMode:
        return 'with_definitions'


class OverrideWrapper(WrapperModel):
    unsupported_settings: ClassVar[frozenset[ModelSettingName]] = frozenset({'temperature'})

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        return frozenset({WebSearchTool})


@pytest.fixture
def inner() -> CapabilityModel:
    return CapabilityModel(profile=ModelProfile(tool_deferral_mode='standalone', tool_addition_mode='by_reference'))


def assert_forwarded_capabilities(model: Model) -> None:
    assert model.tool_deferral_mode == 'standalone'
    assert model.tool_addition_mode == 'by_reference'
    assert model.supported_tool_deferral_modes == frozenset({'standalone'})
    assert model.supported_tool_addition_modes == frozenset({'by_reference'})
    assert model.unsupported_settings == frozenset({'seed', 'presence_penalty'})
    assert model._unsupported_settings() == frozenset({'seed', 'frequency_penalty'})  # pyright: ignore[reportPrivateUsage]
    assert model.compaction_retains_standing_prompt is True
    assert model.supported_native_tools() == frozenset({WebSearchTool, CodeExecutionTool})


def test_wrapper_forwards_capabilities(inner: CapabilityModel) -> None:
    for wrapped in (
        WrapperModel(inner),
        ConcurrencyLimitedModel(inner, limiter=1),
        InstrumentedModel(inner),
        InstrumentedModel(ConcurrencyLimitedModel(inner, limiter=1)),
        WrapperModel(WrapperModel(inner)),
    ):
        assert_forwarded_capabilities(wrapped)


def test_wrapper_forwards_overridden_mode_properties() -> None:
    wrapped = InstrumentedModel(ConcurrencyLimitedModel(PropertyModeModel(), limiter=1))
    assert wrapped.tool_deferral_mode == 'with_tool_search'
    assert wrapped.tool_addition_mode == 'with_definitions'


@pytest.mark.parametrize('wrapper_type', [WrapperModel, ConcurrencyLimitedModel, InstrumentedModel])
def test_wrapper_class_defaults(wrapper_type: type[WrapperModel]) -> None:
    assert wrapper_type.supported_tool_deferral_modes == frozenset()
    assert wrapper_type.supported_tool_addition_modes == frozenset()
    assert wrapper_type.unsupported_settings == frozenset()
    assert wrapper_type.compaction_retains_standing_prompt is False
    supported_native_tools = wrapper_type.supported_native_tools
    assert isinstance(supported_native_tools, MethodType)
    assert supported_native_tools.__self__ is wrapper_type
    assert supported_native_tools() == frozenset()


def test_wrapper_subclass_keeps_its_overrides(inner: CapabilityModel) -> None:
    wrapped = OverrideWrapper(inner)
    assert OverrideWrapper.unsupported_settings == wrapped.unsupported_settings == frozenset({'temperature'})
    assert wrapped._unsupported_settings() == frozenset(  # pyright: ignore[reportPrivateUsage]
        {'temperature', 'seed', 'frequency_penalty'}
    )
    assert OverrideWrapper.supported_native_tools() == wrapped.supported_native_tools() == frozenset({WebSearchTool})


def test_wrapper_dataclass_fields() -> None:
    assert tuple(field.name for field in fields(WrapperModel)) == ('wrapped',)


def test_wrapper_deepcopy(inner: CapabilityModel) -> None:
    wrapped = WrapperModel(inner)
    copied = deepcopy(wrapped)
    assert copied is not wrapped
    assert copied.wrapped is not inner
    assert_forwarded_capabilities(copied)

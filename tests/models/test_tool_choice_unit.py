"""Unit tests for the `resolve_tool_choice` function and provider-specific tool_choice handling.

The provider-specific tests use model.request() directly because they test error paths that are
only reachable during direct model requests. Agent.run() validates tool_choice at a higher level
and blocks 'required' and list[str] values before they reach the model-specific validation code.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from pydantic_ai.exceptions import ModelFeatureUnsupportedError, UserError
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models._tool_choice import resolve_tool_choice
from pydantic_ai.native_tools import CodeExecutionTool, WebSearchTool
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings, ThinkingLevel, ToolChoice, ToolOrOutput
from pydantic_ai.tools import ToolDefinition, ToolDefinitionKind

from ..conftest import try_import

with try_import() as anthropic_available:
    from anthropic.types.beta import BetaToolChoiceParam

    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.models.anthropic._thinking_type import request_allows_tool_forcing
    from pydantic_ai.profiles.anthropic import AnthropicModelProfile, anthropic_model_profile
    from pydantic_ai.providers.anthropic import AnthropicProvider

with try_import() as bedrock_available:
    from pydantic_ai.models.bedrock import (
        BedrockConverseModel,
        BedrockModelSettings,
        _support_tool_forcing as bedrock_support_tool_forcing,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.bedrock import BedrockModelProfile, BedrockProvider

with try_import() as openai_available:
    from pydantic_ai.models.openai import (
        OpenAIChatModel,
        OpenAIChatModelSettings,
        OpenAIResponsesModel,
        OpenAIResponsesModelSettings,
    )
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.openai import OpenAIProvider

with try_import() as google_available:
    from google.genai import Client

    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

with try_import() as xai_available:
    from pydantic_ai.models.xai import XaiModel, XaiModelSettings
    from pydantic_ai.profiles.grok import GrokModelProfile
    from pydantic_ai.providers.xai import XaiProvider

with try_import() as google_interactions_available:
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel

with try_import() as groq_available:
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider

with try_import() as mistral_available:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as huggingface_available:
    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.providers.huggingface import HuggingFaceProvider

with try_import() as cohere_available:
    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.providers.cohere import CohereProvider

# Skip marks derived once from the try_import flags above.
skip_if_no_anthropic = pytest.mark.skipif(not anthropic_available(), reason='anthropic not installed')
skip_if_no_bedrock = pytest.mark.skipif(not bedrock_available(), reason='bedrock not installed')
skip_if_no_openai = pytest.mark.skipif(not openai_available(), reason='openai not installed')
skip_if_no_google = pytest.mark.skipif(not google_available(), reason='google not installed')
skip_if_no_xai = pytest.mark.skipif(not xai_available(), reason='xai not installed')
skip_if_no_google_interactions = pytest.mark.skipif(
    not google_interactions_available(), reason='google interactions not installed'
)
skip_if_no_groq = pytest.mark.skipif(not groq_available(), reason='groq not installed')
skip_if_no_mistral = pytest.mark.skipif(not mistral_available(), reason='mistral not installed')
skip_if_no_huggingface = pytest.mark.skipif(not huggingface_available(), reason='huggingface not installed')
skip_if_no_cohere = pytest.mark.skipif(not cohere_available(), reason='cohere not installed')


def make_tool(name: str, *, strict: bool | None = None) -> ToolDefinition:
    return ToolDefinition(name=name, strict=strict)


# =============================================================================
# resolve_tool_choice tests
# =============================================================================


SIMPLE_CASES = [
    dict(
        id='auto_with_text_output',
        tool_choice='auto',
        params_kwargs={'allow_text_output': True},
        expected='auto',
    ),
    dict(
        id='auto_without_text_output',
        tool_choice='auto',
        params_kwargs={'function_tools': [make_tool('x')], 'allow_text_output': False},
        expected='required',
    ),
    dict(
        id='none_defaults_to_auto',
        tool_choice=None,
        params_kwargs={'allow_text_output': True},
        expected='auto',
    ),
    dict(
        id='none_with_text_output',
        tool_choice='none',
        params_kwargs={'function_tools': [make_tool('x')], 'allow_text_output': True},
        expected='none',
    ),
    dict(
        id='none_only_output_tools_no_direct_output',
        tool_choice='none',
        params_kwargs={'function_tools': [], 'output_tools': [make_tool('final_result')], 'allow_text_output': False},
        expected='required',
    ),
    dict(
        id='required_with_function_tools',
        tool_choice='required',
        params_kwargs={'function_tools': [make_tool('x')], 'allow_text_output': True},
        expected='required',
    ),
    dict(
        id='list_exact_match',
        tool_choice=['a', 'b'],
        params_kwargs={'function_tools': [make_tool('a'), make_tool('b')], 'allow_text_output': True},
        expected='required',
    ),
    dict(
        id='list_exact_match_function_and_output_tools',
        tool_choice=['a', 'b', 'final_result'],
        params_kwargs={
            'function_tools': [make_tool('a'), make_tool('b')],
            'output_tools': [make_tool('final_result')],
            'allow_text_output': True,
        },
        expected='required',
    ),
    dict(
        id='tool_or_output_empty_no_output_tools',
        tool_choice=ToolOrOutput(function_tools=[]),
        params_kwargs={'allow_text_output': True},
        expected='none',
    ),
    dict(
        id='tool_or_output_exact_match_no_direct_output',
        tool_choice=ToolOrOutput(function_tools=['a']),
        params_kwargs={
            'function_tools': [make_tool('a')],
            'output_tools': [make_tool('final_result')],
            'allow_text_output': False,
        },
        expected='required',
    ),
    dict(
        id='tool_or_output_exact_match_with_direct_output',
        tool_choice=ToolOrOutput(function_tools=['a']),
        params_kwargs={
            'function_tools': [make_tool('a')],
            'output_tools': [make_tool('final_result')],
            'allow_text_output': True,
        },
        expected='auto',
    ),
]


@pytest.mark.parametrize('case', SIMPLE_CASES, ids=lambda c: c['id'])
def test_resolve_tool_choice_simple(case: dict[str, Any]):
    """Tests where resolve_tool_choice returns a simple string mode."""
    tool_choice = case['tool_choice']
    params_kwargs = case['params_kwargs']
    expected = case['expected']

    settings: ModelSettings | None = {'tool_choice': tool_choice} if tool_choice is not None else None
    params = ModelRequestParameters(**params_kwargs)
    assert resolve_tool_choice(settings, params) == expected


TUPLE_CASES = [
    dict(
        id='none_output_tools_direct_output',
        tool_choice='none',
        params_kwargs={
            'function_tools': [make_tool('func')],
            'output_tools': [make_tool('final_result')],
            'allow_text_output': True,
        },
        expected_mode='auto',
        expected_tools={'final_result'},
    ),
    dict(
        id='none_output_tools_no_direct_output',
        tool_choice='none',
        params_kwargs={
            'function_tools': [make_tool('func')],
            'output_tools': [make_tool('final_result')],
            'allow_text_output': False,
        },
        expected_mode='required',
        expected_tools={'final_result'},
    ),
    dict(
        id='list_subset',
        tool_choice=['a', 'c'],
        params_kwargs={'function_tools': [make_tool('a'), make_tool('b'), make_tool('c')], 'allow_text_output': True},
        expected_mode='required',
        expected_tools={'a', 'c'},
    ),
    dict(
        id='list_one_of_multiple_output_tools',
        tool_choice=['result_a'],
        params_kwargs={
            'output_tools': [make_tool('result_a'), make_tool('result_b')],
            'allow_text_output': True,
        },
        expected_mode='required',
        expected_tools={'result_a'},
    ),
    dict(
        id='list_mixed_function_and_output_subset',
        tool_choice=['a', 'result_a'],
        params_kwargs={
            'function_tools': [make_tool('a'), make_tool('b')],
            'output_tools': [make_tool('result_a'), make_tool('result_b')],
            'allow_text_output': True,
        },
        expected_mode='required',
        expected_tools={'a', 'result_a'},
    ),
    dict(
        id='tool_or_output_empty_with_output_tools_direct_output',
        tool_choice=ToolOrOutput(function_tools=[]),
        params_kwargs={'output_tools': [make_tool('final_result')], 'allow_text_output': True},
        expected_mode='auto',
        expected_tools={'final_result'},
    ),
    dict(
        id='tool_or_output_empty_with_output_tools_no_direct_output',
        tool_choice=ToolOrOutput(function_tools=[]),
        params_kwargs={'output_tools': [make_tool('final_result')], 'allow_text_output': False},
        expected_mode='required',
        expected_tools={'final_result'},
    ),
    dict(
        id='tool_or_output_subset_with_direct_output',
        tool_choice=ToolOrOutput(function_tools=['a']),
        params_kwargs={
            'function_tools': [make_tool('a'), make_tool('b')],
            'output_tools': [make_tool('final_result')],
            'allow_text_output': True,
        },
        expected_mode='auto',
        expected_tools={'a', 'final_result'},
    ),
    dict(
        id='tool_or_output_subset_without_direct_output',
        tool_choice=ToolOrOutput(function_tools=['a']),
        params_kwargs={
            'function_tools': [make_tool('a'), make_tool('b')],
            'output_tools': [make_tool('final_result')],
            'allow_text_output': False,
        },
        expected_mode='required',
        expected_tools={'a', 'final_result'},
    ),
]


@pytest.mark.parametrize('case', TUPLE_CASES, ids=lambda c: c['id'])
def test_resolve_tool_choice_tuple(case: dict[str, Any]):
    """Tests where resolve_tool_choice returns a (mode, tools) tuple."""
    tool_choice = case['tool_choice']
    params_kwargs = case['params_kwargs']
    expected_mode = case['expected_mode']
    expected_tools = case['expected_tools']

    params = ModelRequestParameters(**params_kwargs)
    result = resolve_tool_choice({'tool_choice': tool_choice}, params)
    assert result[0] == expected_mode and set(result[1]) == expected_tools


RAISES_CASES = [
    dict(
        id='required_no_function_tools',
        tool_choice='required',
        params_kwargs={'allow_text_output': True},
        match='no function tools are defined',
    ),
    dict(
        id='list_all_invalid',
        tool_choice=['x', 'y'],
        params_kwargs={'function_tools': [make_tool('a'), make_tool('b')], 'allow_text_output': True},
        match=r'Invalid tool names in `tool_choice`:.*Known tools:',
    ),
    dict(
        id='list_invalid_no_function_tools',
        tool_choice=['x'],
        params_kwargs={'function_tools': [], 'allow_text_output': True},
        match=r'Invalid tool names.*Known tools: none',
    ),
    dict(
        id='tool_or_output_all_invalid',
        tool_choice=ToolOrOutput(function_tools=['x', 'y']),
        params_kwargs={
            'function_tools': [make_tool('a'), make_tool('b')],
            'output_tools': [make_tool('final_result')],
            'allow_text_output': True,
        },
        match=r'Invalid tool names in `tool_choice`:.*Known function tools:',
    ),
    dict(
        id='single_withheld',
        tool_choice=['hidden'],
        params_kwargs={
            'function_tools': [make_tool('hidden')],
            'tool_visibility': {'hidden': 'withheld'},
            'allow_text_output': True,
        },
        match=r"No tool in `tool_choice` is currently available: \['hidden'\]",
    ),
    dict(
        # `required` with every function tool withheld would put `required` next to an empty
        # `tools` list on the wire — fail loudly instead of letting the provider reject or
        # silently degrade.
        id='required_all_withheld',
        tool_choice='required',
        params_kwargs={
            'function_tools': [
                make_tool('hidden_a'),
                make_tool('hidden_b'),
            ],
            'tool_visibility': {'hidden_a': 'withheld', 'hidden_b': 'withheld'},
            'allow_text_output': True,
        },
        match=r'"required", but every function tool is hidden until revealed',
    ),
]


def test_resolve_tool_choice_allows_deferred_declaration() -> None:
    params = ModelRequestParameters(
        function_tools=[make_tool('corpus_tool')],
        tool_visibility={'corpus_tool': 'deferred'},
        allow_text_output=True,
    )
    assert resolve_tool_choice({'tool_choice': ['corpus_tool']}, params) == 'required'


def test_resolve_tool_choice_filters_hidden_names_when_one_is_available() -> None:
    params = ModelRequestParameters(
        function_tools=[make_tool('visible'), make_tool('hidden')],
        tool_visibility={'visible': 'visible', 'hidden': 'withheld'},
        allow_text_output=True,
    )
    assert resolve_tool_choice({'tool_choice': ['visible', 'hidden']}, params) == ('required', {'visible'})


def test_resolve_tool_choice_keeps_via_history_names() -> None:
    """A `'via_history'` definition travels on the tool-addition channel and stays forcible, so it must survive the
    hidden-name filter: GPT-5.6 and later accept the item-only name, and `OpenAIResponsesModel` redeclares it in
    `tools` for earlier models when the request uses no server-side state."""
    params = ModelRequestParameters(
        function_tools=[make_tool('visible'), make_tool('revealed')],
        tool_visibility={'visible': 'visible', 'revealed': 'via_history'},
        allow_text_output=True,
    )
    assert resolve_tool_choice({'tool_choice': ['revealed']}, params) == ('required', {'revealed'})


def test_resolve_tool_choice_required_with_only_via_history_tools() -> None:
    """`required` stays valid when every function tool travels via the tool-addition channel:
    the definitions are on the wire in history items, and OpenAI accepts `required` with an
    empty `tools` array in that shape (live-verified)."""
    params = ModelRequestParameters(
        function_tools=[make_tool('revealed_a'), make_tool('revealed_b')],
        tool_visibility={'revealed_a': 'via_history', 'revealed_b': 'via_history'},
        allow_text_output=True,
    )
    assert resolve_tool_choice({'tool_choice': 'required'}, params) == 'required'


def test_resolve_tool_choice_tool_or_output_degrades_to_output_tools_when_all_hidden() -> None:
    """`ToolOrOutput` naming only hidden function tools keeps the run alive: with output tools
    still usable, the choice degrades to those instead of raising."""
    params = ModelRequestParameters(
        function_tools=[make_tool('hidden')],
        output_tools=[make_tool('final_result')],
        tool_visibility={'hidden': 'withheld'},
        allow_text_output=True,
    )
    assert resolve_tool_choice({'tool_choice': ToolOrOutput(function_tools=['hidden'])}, params) == (
        'auto',
        {'final_result'},
    )


def test_resolve_tool_choice_rejects_choice_reduced_to_unknown_names() -> None:
    """`['hidden', 'typo']` must not reach the wire as `required` targeting only the typo:
    the hidden name is filtered, the unknown one passes through by the dynamic-availability
    rule, and a choice left with no available name fails loudly instead."""
    params = ModelRequestParameters(
        function_tools=[make_tool('hidden')],
        tool_visibility={'hidden': 'withheld'},
        allow_text_output=True,
    )
    with (
        pytest.warns(UserWarning, match=r'not currently available and will be ignored'),
        pytest.raises(UserError, match=r"No tool in `tool_choice` is currently available: \['hidden', 'typo'\]"),
    ):
        resolve_tool_choice({'tool_choice': ['hidden', 'typo']}, params)


@pytest.mark.parametrize('case', RAISES_CASES, ids=lambda c: c['id'])
def test_resolve_tool_choice_raises(case: dict[str, Any]):
    """Tests where resolve_tool_choice raises UserError."""
    tool_choice = case['tool_choice']
    params_kwargs = case['params_kwargs']
    match = case['match']

    params = ModelRequestParameters(**params_kwargs)
    with pytest.raises(UserError, match=match):
        resolve_tool_choice({'tool_choice': tool_choice}, params)


WARNS_CASES = [
    dict(
        id='list_partial_invalid',
        tool_choice=['a', 'typo'],
        params_kwargs={'function_tools': [make_tool('a'), make_tool('b')], 'allow_text_output': True},
        match=r"Some tools.*'typo'.*Known tools: \['a', 'b'\]",
        expected_mode='required',
        expected_tools={'a', 'typo'},
    ),
    dict(
        id='tool_or_output_partial_invalid',
        tool_choice=ToolOrOutput(function_tools=['a', 'typo']),
        params_kwargs={
            'function_tools': [make_tool('a'), make_tool('b')],
            'output_tools': [make_tool('final_result')],
            'allow_text_output': True,
        },
        match=r"Some tools.*'typo'.*Known function tools: \['a', 'b'\]",
        expected_mode='auto',
        expected_tools={'a', 'final_result', 'typo'},
    ),
]


@pytest.mark.parametrize('case', WARNS_CASES, ids=lambda c: c['id'])
def test_resolve_tool_choice_partial_invalid_warns(case: dict[str, Any]):
    """Partial-invalid tool names emit a warning (not an error) to support dynamic tool availability."""
    params = ModelRequestParameters(**case['params_kwargs'])
    with pytest.warns(UserWarning, match=case['match']):
        result = resolve_tool_choice({'tool_choice': case['tool_choice']}, params)
    assert isinstance(result, tuple)
    assert result[0] == case['expected_mode']
    assert set(result[1]) == case['expected_tools']


# =============================================================================
# Provider-specific tool_choice tests
# =============================================================================


@pytest.mark.parametrize('tool_choice', ['required', ['my_tool']], ids=['required', 'list'])
@pytest.mark.parametrize(
    'provider_name',
    [
        pytest.param('anthropic', marks=skip_if_no_anthropic),
        pytest.param('bedrock', marks=skip_if_no_bedrock),
    ],
)
async def test_thinking_with_forced_tool_choice_raises(
    provider_name: str, tool_choice: Any, allow_model_requests: None
):
    """Providers don't support forcing tool use with thinking mode enabled."""
    if provider_name == 'anthropic':
        m = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test-key'))
        settings: Any = {
            'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 1024},
            'tool_choice': tool_choice,
        }
        match = "Extended thinking doesn't support forcing tool use"
    else:  # bedrock
        mock_client = MagicMock()
        provider = BedrockProvider(bedrock_client=mock_client)
        profile = BedrockModelProfile(
            bedrock_supports_tool_choice=True,
            bedrock_thinking_variant='anthropic',
        )
        m = BedrockConverseModel('test-model', provider=provider, profile=profile)
        settings = {
            'bedrock_additional_model_requests_fields': {'thinking': {'type': 'enabled', 'budget_tokens': 1024}},
            'tool_choice': tool_choice,
        }
        match = "Extended thinking doesn't support forcing tool use"

    params = ModelRequestParameters(function_tools=[make_tool('my_tool')], allow_text_output=True)
    with pytest.raises(UserError, match=match):
        await m.request([ModelRequest.user_text_prompt('test')], settings, params)


@pytest.mark.parametrize('tool_choice', ['required', ['my_tool']], ids=['required', 'list'])
@pytest.mark.parametrize(
    'provider_name',
    [
        pytest.param('bedrock', marks=skip_if_no_bedrock),
        pytest.param('openai', marks=skip_if_no_openai),
    ],
)
async def test_unsupported_profile_with_forced_tool_choice_raises(
    provider_name: str, tool_choice: Any, allow_model_requests: None
):
    """Models without tool_choice support raise UserError when forcing tool use."""
    mock_client = MagicMock()
    if provider_name == 'bedrock':
        provider = BedrockProvider(bedrock_client=mock_client)
        profile = BedrockModelProfile(bedrock_supports_tool_choice=False)
        m = BedrockConverseModel('us.amazon.nova-lite-v1:0', provider=provider, profile=profile)
    else:  # openai
        provider = OpenAIProvider(openai_client=mock_client)
        profile = OpenAIModelProfile(supports_forced_tool_choice=False)
        m = OpenAIChatModel('gpt-4o-mini', provider=provider, profile=profile)

    params = ModelRequestParameters(function_tools=[make_tool('my_tool')], allow_text_output=True)
    with pytest.raises(UserError, match=r'tool_choice=.* is not supported by model'):
        await m.request([ModelRequest.user_text_prompt('test')], {'tool_choice': tool_choice}, params)


@pytest.mark.parametrize(
    'provider_name',
    [
        pytest.param('anthropic', marks=skip_if_no_anthropic),
        pytest.param('bedrock', marks=skip_if_no_bedrock),
    ],
)
def test_support_tool_forcing_implicit_falls_back(provider_name: str):
    """With extended thinking but no explicit forcing `tool_choice`, forcing falls back without raising."""
    if provider_name == 'anthropic':
        settings: AnthropicModelSettings = {'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 1024}}
        result = request_allows_tool_forcing('test-model', AnthropicModelProfile(), settings, ModelRequestParameters())
    else:  # bedrock
        profile = BedrockModelProfile(
            bedrock_supports_tool_choice=True,
            bedrock_thinking_variant='anthropic',
        )
        settings_bedrock: BedrockModelSettings = {
            'bedrock_additional_model_requests_fields': {'thinking': {'type': 'enabled', 'budget_tokens': 1024}}
        }
        result = bedrock_support_tool_forcing('test-model', profile, settings_bedrock, ModelRequestParameters())
    assert result is False


@skip_if_no_bedrock
def test_bedrock_explicit_tool_forcing_non_anthropic_thinking_errors():
    profile = BedrockModelProfile(
        bedrock_supports_tool_choice=True,
        bedrock_thinking_variant='qwen',
    )
    settings = BedrockModelSettings(thinking=True, tool_choice='required')

    with pytest.raises(UserError, match='with thinking enabled'):
        bedrock_support_tool_forcing('test-model', profile, settings, ModelRequestParameters())


@skip_if_no_bedrock
@pytest.mark.parametrize(
    ('tool_choice_value', 'expected_tool_choice'),
    [
        pytest.param('required', {'any': {}}, id='required'),
        pytest.param(['tool_a'], {'tool': {'name': 'tool_a'}}, id='single_tool'),
    ],
)
def test_bedrock_xai_grok_forces_tools_with_thinking(tool_choice_value: Any, expected_tool_choice: dict[str, Any]):
    """Grok always reasons on Converse and accepts `toolChoice` `any`/`tool`, so thinking does not block forcing.

    Not a VCR test: the recording account has no Grok access on Converse.
    """
    provider = BedrockProvider(bedrock_client=MagicMock())
    model = BedrockConverseModel('us.xai.grok-4.6', provider=provider)
    params = ModelRequestParameters(function_tools=[make_tool('tool_a'), make_tool('tool_b')], thinking='high')

    tool_config = model._map_tool_config(params, BedrockModelSettings(tool_choice=tool_choice_value), [])  # pyright: ignore[reportPrivateUsage]

    assert tool_config is not None
    assert tool_config.get('toolChoice') == expected_tool_choice


@skip_if_no_bedrock
@pytest.mark.parametrize('output_mode', ['auto', 'tool'])
def test_bedrock_xai_grok_keeps_tool_output_with_thinking(output_mode: Literal['auto', 'tool']):
    """Grok keeps tool output while it thinks, since Converse accepts the forced `toolChoice` Tool Output relies on.

    Not a VCR test: the recording account has no Grok access on Converse.
    """
    provider = BedrockProvider(bedrock_client=MagicMock())
    model = BedrockConverseModel('us.xai.grok-4.6', provider=provider)
    params = ModelRequestParameters(
        output_mode=output_mode,
        output_tools=[make_tool('final_result')],
        allow_text_output=False,
        thinking='high',
    )

    _, prepared = model.prepare_request(None, params)

    assert prepared.output_mode == 'tool'


@skip_if_no_bedrock
def test_bedrock_anthropic_tool_choice_profile_override_disables_forcing():
    profile = cast(
        BedrockModelProfile,
        {
            'bedrock_supports_tool_choice': False,
            'bedrock_thinking_variant': 'anthropic',
            'supports_forced_tool_choice': True,
        },
    )
    settings = BedrockModelSettings(tool_choice='required')

    with pytest.raises(UserError, match='does not support forcing tool use'):
        bedrock_support_tool_forcing('test-model', profile, settings, ModelRequestParameters())


@skip_if_no_anthropic
@pytest.mark.parametrize(
    'settings,params_thinking,expected',
    [
        pytest.param(
            {'anthropic_thinking': {'type': 'disabled'}},
            None,
            True,
            id='disabled_thinking_allows_forcing',
        ),
        pytest.param(
            {'thinking': True},
            None,
            False,
            id='unified_thinking_blocks_forcing',
        ),
        pytest.param(
            {'thinking': 'high'},
            None,
            False,
            id='unified_thinking_effort_blocks_forcing',
        ),
        pytest.param(
            {'thinking': False},
            None,
            True,
            id='unified_thinking_false_allows_forcing',
        ),
        pytest.param(
            {'anthropic_thinking': {'type': 'adaptive'}},
            None,
            True,
            id='provider_specific_adaptive_allows_forcing',
        ),
        pytest.param(
            {'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 1024}, 'thinking': False},
            None,
            False,
            id='provider_specific_takes_precedence',
        ),
        pytest.param(
            {'anthropic_thinking': {'type': 'disabled'}},
            'high',
            True,
            id='provider_specific_disabled_takes_precedence_over_params_thinking',
        ),
    ],
)
def test_support_tool_forcing_thinking_detection(settings: Any, params_thinking: ThinkingLevel | None, expected: bool):
    """Thinking detection checks anthropic_thinking, unified thinking field, and `params.thinking`.

    `anthropic_thinking` wins over both unified sources, matching `_translate_thinking`: with an
    explicit `{'type': 'disabled'}` the wire payload really does disable thinking, so forcing stays
    available even though `Model.prepare_request` moved a unified `thinking` into `params.thinking`.
    """
    result = request_allows_tool_forcing(
        'test-model', AnthropicModelProfile(), settings, ModelRequestParameters(thinking=params_thinking)
    )
    assert result is expected


@skip_if_no_anthropic
@pytest.mark.parametrize(
    'supports_adaptive_thinking,expected',
    [
        pytest.param(True, True, id='adaptive_profile_unified_thinking_allows_forcing'),
        pytest.param(False, False, id='non_adaptive_profile_unified_thinking_blocks_forcing'),
    ],
)
def test_support_tool_forcing_adaptive_profile_mapping(supports_adaptive_thinking: bool, expected: bool):
    """Unified thinking maps to adaptive thinking, which accepts forcing, on adaptive-capable profiles and to
    extended thinking, which rejects it, otherwise. The hand-built profile doesn't set
    `forced_tool_choice_disables_thinking`, so this pins the extended-thinking rule on its own."""
    settings: AnthropicModelSettings = {'thinking': 'high'}
    profile = AnthropicModelProfile(anthropic_supports_adaptive_thinking=supports_adaptive_thinking)
    result = request_allows_tool_forcing('test-model', profile, settings, ModelRequestParameters())
    assert result is expected


@skip_if_no_anthropic
def test_support_tool_forcing_suggests_adaptive_thinking_when_the_model_supports_it():
    """On an adaptive-capable model, explicit extended thinking still blocks forcing — but the error
    points at the mode that doesn't."""
    settings: AnthropicModelSettings = {
        'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 1024},
        'tool_choice': 'required',
    }
    with pytest.raises(
        UserError,
        match=re.escape(
            "tool_choice='required' is not supported by model 'test-model'. Extended thinking doesn't support "
            "forcing tool use. Disable thinking or use `tool_choice='auto'`. Alternatively, "
            "`anthropic_thinking={'type': 'adaptive'}` supports forcing."
        ),
    ):
        request_allows_tool_forcing(
            'test-model',
            AnthropicModelProfile(anthropic_supports_adaptive_thinking=True),
            settings,
            ModelRequestParameters(),
        )


@skip_if_no_anthropic
def test_support_tool_forcing_rejects_unsupported_model_with_adaptive_thinking():
    """Models with supports_forced_tool_choice=False reject explicit forcing even with adaptive thinking."""
    settings: AnthropicModelSettings = {
        'anthropic_thinking': {'type': 'adaptive'},
        'tool_choice': 'required',
    }
    with pytest.raises(UserError, match='This model does not support forcing tool use'):
        request_allows_tool_forcing(
            'test-model', AnthropicModelProfile(supports_forced_tool_choice=False), settings, ModelRequestParameters()
        )


@skip_if_no_anthropic
@pytest.mark.parametrize(
    'settings',
    [
        pytest.param({'anthropic_thinking': {'type': 'adaptive'}, 'tool_choice': 'required'}, id='adaptive'),
        pytest.param({'anthropic_thinking': {'type': 'disabled'}, 'tool_choice': 'required'}, id='disabled'),
    ],
)
def test_haiku_5_5_supports_forced_tool_choice_with_adaptive_or_disabled_thinking(settings: AnthropicModelSettings):
    """Haiku 5.5 accepts forced tool choice with either adaptive or disabled thinking."""
    model_profile = anthropic_model_profile('claude-haiku-5-5')
    assert model_profile is not None
    profile = AnthropicModelProfile(**model_profile)
    assert (
        request_allows_tool_forcing(
            'claude-haiku-5-5', profile, settings, ModelRequestParameters(function_tools=[make_tool('my_tool')])
        )
        is True
    )


@pytest.mark.parametrize(
    'provider_name',
    [
        pytest.param('anthropic', marks=skip_if_no_anthropic),
        pytest.param('bedrock', marks=skip_if_no_bedrock),
    ],
)
def test_support_tool_forcing_reads_params_thinking(provider_name: str):
    """Regression: `Model.prepare_request` strips unified `thinking` from `model_settings` into
    `model_request_parameters.thinking` before tool-choice helpers run, so the helpers must
    inspect `params.thinking` — not just `model_settings`.
    """
    params = ModelRequestParameters(thinking=True)
    if provider_name == 'anthropic':
        # Empty settings simulates post-strip state
        result = request_allows_tool_forcing('test-model', AnthropicModelProfile(), {}, params)
    else:
        profile = BedrockModelProfile(bedrock_supports_tool_choice=True)
        result = bedrock_support_tool_forcing('test-model', profile, {}, params)
    assert result is False


@skip_if_no_bedrock
def test_bedrock_single_tool_fallback_filters_when_unsupported():
    """When a Bedrock model can't force a single tool (here: thinking enabled blocks `toolChoice.tool`),
    the single-output-tool path must trim `tool_defs` to the forced name and emit `toolChoice={'auto': {}}`.
    The cache-preserving full-array shape only applies when `_support_tool_forcing` returns True.

    The thinking-enabled fallback is reached because `tool_choice='none'` + one output tool
    + no direct output resolves to `('required', {single_name})`, and `_support_tool_forcing`
    returns False (without raising) because explicit `tool_choice` is `'none'`, not `'required'`/list.
    """
    mock_client = MagicMock()
    provider = BedrockProvider(bedrock_client=mock_client)
    profile = BedrockModelProfile(bedrock_supports_tool_choice=True)
    model = BedrockConverseModel('us.amazon.nova-lite-v1:0', provider=provider, profile=profile)
    params = ModelRequestParameters(
        function_tools=[make_tool('helper_tool')],
        output_tools=[make_tool('final_result')],
        allow_text_output=False,
        thinking=True,
    )

    tool_config = model._map_tool_config(params, BedrockModelSettings(tool_choice='none'), [])  # pyright: ignore[reportPrivateUsage]

    assert tool_config is not None
    assert tool_config.get('toolChoice') == {'auto': {}}
    assert [tool['toolSpec']['name'] for tool in tool_config['tools'] if 'toolSpec' in tool] == ['final_result']


@skip_if_no_bedrock
@pytest.mark.parametrize(
    'tool_choice_value,function_tool_names,output_tool_names,expected_forced_name,expected_tool_names',
    [
        pytest.param(
            ToolOrOutput(function_tools=[]),
            ['helper_tool'],
            ['final_result'],
            'final_result',
            ['helper_tool', 'final_result'],
            id='tool_or_output_empty_with_single_output_tool',
        ),
        pytest.param(
            ToolOrOutput(function_tools=['tool_a']),
            ['tool_a', 'tool_b'],
            [],
            'tool_a',
            ['tool_a', 'tool_b'],
            id='tool_or_output_single_function_tool_subset',
        ),
    ],
)
def test_bedrock_tool_or_output_single_resolved_preserves_cache(
    tool_choice_value: Any,
    function_tool_names: list[str],
    output_tool_names: list[str],
    expected_forced_name: str,
    expected_tool_names: list[str],
):
    """`ToolOrOutput` paths that resolve to `('required', {single_name})` on a supporting model
    must preserve the full tools array and force via `toolChoice.tool` (no client-side filter).

    Covers the two `resolve_tool_choice` branches that aren't pinned by the explicit-list
    (`list_single`) or `tool_choice='none'` (`none_with_output`) matrix tests.
    """
    mock_client = MagicMock()
    provider = BedrockProvider(bedrock_client=mock_client)
    profile = BedrockModelProfile(bedrock_supports_tool_choice=True)
    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=provider, profile=profile)
    params = ModelRequestParameters(
        function_tools=[make_tool(n) for n in function_tool_names],
        output_tools=[make_tool(n) for n in output_tool_names],
        allow_text_output=False,
    )

    tool_config = model._map_tool_config(params, BedrockModelSettings(tool_choice=tool_choice_value), [])  # pyright: ignore[reportPrivateUsage]

    assert tool_config is not None
    assert tool_config.get('toolChoice') == {'tool': {'name': expected_forced_name}}
    assert [tool['toolSpec']['name'] for tool in tool_config['tools'] if 'toolSpec' in tool] == expected_tool_names


# =============================================================================
# Provider-specific tests that don't fit the consolidated patterns
# =============================================================================


@skip_if_no_bedrock
@pytest.mark.parametrize(
    'supports_json_schema,expected_output_mode',
    [
        pytest.param(True, 'native', id='native'),
        pytest.param(False, 'prompted', id='prompted'),
    ],
)
def test_bedrock_prepare_request_thinking_auto_output_mode(supports_json_schema: bool, expected_output_mode: str):
    """When thinking + output tools + auto mode, convert to native or prompted based on profile."""
    mock_client = MagicMock()
    provider = BedrockProvider(bedrock_client=mock_client)
    profile = BedrockModelProfile(
        supports_json_schema_output=supports_json_schema,
        bedrock_thinking_variant='anthropic',
    )
    m = BedrockConverseModel('test-model', provider=provider, profile=profile)

    settings: BedrockModelSettings = {
        'bedrock_additional_model_requests_fields': {'thinking': {'type': 'enabled', 'budget_tokens': 1024}}
    }
    params = ModelRequestParameters(
        output_tools=[make_tool('final_result')],
        output_mode='auto',
        allow_text_output=True,
    )

    _, result_params = m.prepare_request(settings, params)
    assert result_params.output_mode == expected_output_mode


@skip_if_no_google
def test_google_auto_tuple_filters_tool_defs():
    """When resolve_tool_choice returns ('auto', [...]), Google filters tool_defs to only include allowed tools."""
    provider = GoogleProvider(client=Client(vertexai=False, api_key='mock-api-key'))
    m = GoogleModel('gemini-2.0-flash', provider=provider)
    params = ModelRequestParameters(
        function_tools=[make_tool('func')],
        output_tools=[make_tool('final_result')],
        allow_text_output=True,
    )

    tools, tool_config, _ = m._get_tool_config(params, {'tool_choice': 'none'})  # pyright: ignore[reportPrivateUsage]

    assert tools is not None
    assert len(tools) == 1
    assert tools[0]['function_declarations'][0]['name'] == 'final_result'  # pyright: ignore[reportTypedDictNotRequiredAccess,reportOptionalSubscript]
    assert tool_config is not None
    assert tool_config['function_calling_config']['mode'].name == 'AUTO'  # pyright: ignore[reportTypedDictNotRequiredAccess,reportOptionalMemberAccess,reportOptionalSubscript,reportUnknownMemberType]


@skip_if_no_google
def test_google_allowed_function_names_ignore_unavailable_tools():
    m = GoogleModel('gemini-2.0-flash', provider=GoogleProvider(client=Client(vertexai=False, api_key='mock-api-key')))
    params = ModelRequestParameters(function_tools=[make_tool('get_time')], allow_text_output=False)

    with pytest.warns(UserWarning, match='not currently available'):
        _, tool_config, _ = m._get_tool_config(params, {'tool_choice': ['get_time', 'missing']})  # pyright: ignore[reportPrivateUsage]

    assert tool_config is not None
    config = tool_config['function_calling_config']  # pyright: ignore[reportTypedDictNotRequiredAccess]
    assert config is not None
    assert config['allowed_function_names'] == ['get_time']  # pyright: ignore[reportTypedDictNotRequiredAccess]


@skip_if_no_openai
@pytest.mark.parametrize(
    'tool_choice,expected_names',
    [
        pytest.param(['tool_b', 'typo', 'tool_c'], ['tool_c', 'tool_b'], id='list'),
        pytest.param(ToolOrOutput(function_tools=['tool_b', 'typo']), ['tool_b', 'final_result'], id='tool_or_output'),
    ],
)
def test_openai_responses_allowed_tools_ignore_unavailable_tools(tool_choice: ToolChoice, expected_names: list[str]):
    """`allowed_tools` drops the names `resolve_tool_choice` warns it will ignore, and keeps declaration order.

    A unit test rather than VCR: cassette replay doesn't match on the request body, so only the built payload shows
    an unknown name or a changed order. The live API returns a 400 for an `allowed_tools` name the request doesn't
    define. `tool_b` is revealed via history, so it is absent from `declared_tool_defs`, and GPT-5.6 accepts it in
    `allowed_tools` all the same; earlier models get it redeclared in `tools` without server-side state, which
    `test_tool_availability_delta_resolves_tool_choice_from_revealed_tools` covers.
    """
    m = OpenAIResponsesModel('gpt-5.6', provider=OpenAIProvider(openai_client=MagicMock()))
    params = ModelRequestParameters(
        function_tools=[make_tool('tool_c'), make_tool('tool_a'), make_tool('tool_b')],
        output_tools=[make_tool('final_result')],
        tool_visibility={'tool_b': 'via_history'},
        allow_text_output=False,
    )
    settings: OpenAIResponsesModelSettings = {'tool_choice': tool_choice}

    with pytest.warns(UserWarning, match=re.escape("will be ignored: ['typo']")):
        resolved_tool_choice = resolve_tool_choice(settings, params)
    _, responses_tool_choice = m._get_responses_tool_choice(resolved_tool_choice, settings, params)  # pyright: ignore[reportPrivateUsage]

    assert responses_tool_choice == {
        'type': 'allowed_tools',
        'mode': 'required',
        'tools': [{'type': 'function', 'name': name} for name in expected_names],
    }


NATIVE_TOOL_CONFIG_CASES = [
    dict(
        id='native-only-pre-gemini-3-omits-config',
        model='gemini-2.5-pro',
        request_parameters=ModelRequestParameters(native_tools=[WebSearchTool()]),
        expected_tool_config=None,
    ),
    dict(
        id='native-only-gemini-3-keeps-only-server-side-flag',
        model='gemini-3-flash-preview',
        request_parameters=ModelRequestParameters(native_tools=[WebSearchTool()]),
        expected_tool_config={'include_server_side_tool_invocations': True},
    ),
    dict(
        id='function-tool-keeps-config',
        model='gemini-2.5-pro',
        request_parameters=ModelRequestParameters(function_tools=[make_tool('get_weather')]),
        # A plain `strict=None` tool on a strict-supporting model defaults to `VALIDATED`.
        expected_tool_config={'function_calling_config': {'mode': 'VALIDATED'}},
    ),
    dict(
        id='code-execution-gemini-3-sets-server-side-flag',
        model='gemini-3-flash-preview',
        request_parameters=ModelRequestParameters(
            native_tools=[CodeExecutionTool()], function_tools=[make_tool('get_weather')]
        ),
        expected_tool_config={
            'include_server_side_tool_invocations': True,
            'function_calling_config': {'mode': 'VALIDATED'},
        },
    ),
]


@skip_if_no_google
@pytest.mark.parametrize('case', NATIVE_TOOL_CONFIG_CASES, ids=lambda c: c['id'])
def test_google_native_tool_only_omits_function_calling_config(case: dict[str, Any]):
    """A `function_calling_config` only governs function tools, so it must be omitted when there are
    only native tools: since #3611 Gemini 400s on one with no `function_declarations`.

    Asserted on the request shape directly rather than via VCR: a cassette replay can't catch a
    malformed request, since it replays a recorded response without re-validating against the API.
    """
    m = GoogleModel(case['model'], provider=GoogleProvider(client=Client(vertexai=False, api_key='mock-api-key')))

    _, tool_config, _ = m._get_tool_config(case['request_parameters'], {})  # pyright: ignore[reportPrivateUsage]

    assert tool_config == case['expected_tool_config']


@skip_if_no_xai
async def test_xai_fallback_single_tool_without_required_support(allow_model_requests: None):
    """A resolved single-tool forcing on a no-forcing model falls back to auto and filters tool_defs."""
    mock_client = MagicMock()
    provider = XaiProvider(xai_client=mock_client)
    profile = GrokModelProfile(supports_forced_tool_choice=False)
    m = XaiModel('grok-3-fast', provider=provider, profile=profile)
    params = ModelRequestParameters(function_tools=[make_tool('tool_a'), make_tool('tool_b')], allow_text_output=False)

    tool_defs, tool_choice = m._get_tool_choice({'tool_choice': ToolOrOutput(function_tools=['tool_a'])}, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == 'auto'
    assert set(tool_defs.keys()) == {'tool_a'}


@skip_if_no_xai
async def test_xai_fallback_multiple_tools_without_required_support(allow_model_requests: None):
    """A resolved multi-tool forcing on a no-forcing model falls back to auto with filtering."""
    mock_client = MagicMock()
    provider = XaiProvider(xai_client=mock_client)
    profile = GrokModelProfile(supports_forced_tool_choice=False)
    m = XaiModel('grok-3-fast', provider=provider, profile=profile)
    params = ModelRequestParameters(
        function_tools=[make_tool('tool_a'), make_tool('tool_b'), make_tool('tool_c')], allow_text_output=False
    )

    tool_defs, tool_choice = m._get_tool_choice(  # pyright: ignore[reportPrivateUsage]
        {'tool_choice': ToolOrOutput(function_tools=['tool_a', 'tool_c'])}, params
    )
    assert tool_choice == 'auto'
    assert set(tool_defs.keys()) == {'tool_a', 'tool_c'}


@skip_if_no_anthropic
async def test_anthropic_fallback_single_tool_with_thinking_filters_tool_defs(allow_model_requests: None):
    """`ToolOrOutput` single function tool with thinking enabled falls back to auto and filters tool_defs.

    Explicit `tool_choice=['tool_a']` with thinking would raise UserError before reaching this branch;
    `ToolOrOutput` is the path where the resolved `('required', {single_tool})` actually reaches the fallback.
    """
    m = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='test-key'))
    settings: AnthropicModelSettings = {
        'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 1024},
        'tool_choice': ToolOrOutput(function_tools=['tool_a']),
    }
    params = ModelRequestParameters(function_tools=[make_tool('tool_a'), make_tool('tool_b')], allow_text_output=False)

    tools, tool_choice = m._prepare_tools_and_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == {'type': 'auto'}
    tool_names = {t['name'] for t in tools if isinstance(t, dict) and 'name' in t}
    assert tool_names == {'tool_a'}


@skip_if_no_anthropic
@pytest.mark.parametrize(
    'model_name,expected_tool_choice,expected_tool_names',
    [
        pytest.param('claude-opus-4-6', {'type': 'auto'}, {'tool_a'}, id='adaptive_profile_keeps_thinking'),
        pytest.param('claude-sonnet-4-5', {'type': 'auto'}, {'tool_a'}, id='non_adaptive_profile_falls_back'),
    ],
)
async def test_anthropic_single_tool_forcing_under_unified_thinking(
    allow_model_requests: None,
    model_name: str,
    expected_tool_choice: BetaToolChoiceParam,
    expected_tool_names: set[str],
):
    """A resolved single-tool forcing softens to `auto` with filtered tools whenever the request thinks.

    `Model.prepare_request` strips a unified `thinking` into `params.thinking` (simulated here). It maps to
    adaptive thinking on an adaptive-capable profile, which accepts forcing but answers it without thinking, and
    to extended thinking on the rest, which rejects forcing.
    """
    m = AnthropicModel(model_name, provider=AnthropicProvider(api_key='test-key'))
    settings: AnthropicModelSettings = {'tool_choice': ToolOrOutput(function_tools=['tool_a'])}
    params = ModelRequestParameters(
        function_tools=[make_tool('tool_a'), make_tool('tool_b')], allow_text_output=False, thinking='high'
    )

    tools, tool_choice = m._prepare_tools_and_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == expected_tool_choice
    tool_names = {t['name'] for t in tools if isinstance(t, dict) and 'name' in t}
    assert tool_names == expected_tool_names


# Models that reject a forced `tool_choice` outright, even without thinking (unlike other Anthropic models).
NO_FORCING_ANTHROPIC_MODELS = [
    'claude-fable-5-1',
    'claude-fable-5-2',
    'claude-mythos-5-1',
    'claude-mythos-5-2',
]


@skip_if_no_anthropic
@pytest.mark.parametrize('model_name', NO_FORCING_ANTHROPIC_MODELS)
async def test_anthropic_no_forcing_model_falls_back_to_auto(allow_model_requests: None, model_name: str):
    """Models that reject forcing outright fall back to auto for a resolved `('required', {single_tool})`,
    filtering tool_defs to the requested set."""
    m = AnthropicModel(model_name, provider=AnthropicProvider(api_key='test-key'))
    settings: AnthropicModelSettings = {'tool_choice': ToolOrOutput(function_tools=['tool_a'])}
    params = ModelRequestParameters(function_tools=[make_tool('tool_a'), make_tool('tool_b')], allow_text_output=False)

    tools, tool_choice = m._prepare_tools_and_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == {'type': 'auto'}
    tool_names = {t['name'] for t in tools if isinstance(t, dict) and 'name' in t}
    assert tool_names == {'tool_a'}


@skip_if_no_anthropic
@pytest.mark.parametrize('model_name', NO_FORCING_ANTHROPIC_MODELS)
@pytest.mark.parametrize('tool_choice', ['required', ['tool_a']])
async def test_anthropic_no_forcing_model_explicit_forcing_raises(
    allow_model_requests: None, model_name: str, tool_choice: ToolChoice
):
    """An explicit forcing `tool_choice` (`'required'` or a list of tools) raises on models that reject
    forcing outright, since we can't silently downgrade a user's explicit request."""
    m = AnthropicModel(model_name, provider=AnthropicProvider(api_key='test-key'))
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=True)
    settings: AnthropicModelSettings = {'tool_choice': tool_choice}
    with pytest.raises(UserError, match=r'This model does not support forcing tool use'):
        m._prepare_tools_and_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]


@skip_if_no_openai
async def test_openai_chat_fallback_single_tool_uses_allowed_tools(allow_model_requests: None):
    """`ToolOrOutput` single function tool on a no-forcing OpenAI model uses `allowed_tools` to preserve cache."""
    provider = OpenAIProvider(api_key='test-key')
    profile = OpenAIModelProfile(supports_forced_tool_choice=False)
    m = OpenAIChatModel('gpt-4o-mini', provider=provider, profile=profile)
    params = ModelRequestParameters(function_tools=[make_tool('tool_a'), make_tool('tool_b')], allow_text_output=True)

    tools, tool_choice = m._get_tool_choice(  # pyright: ignore[reportPrivateUsage]
        {'tool_choice': ToolOrOutput(function_tools=['tool_a'])}, params
    )
    assert tool_choice == {
        'type': 'allowed_tools',
        'allowed_tools': {'mode': 'auto', 'tools': [{'type': 'function', 'function': {'name': 'tool_a'}}]},
    }
    assert [t['function']['name'] for t in tools] == ['tool_a', 'tool_b']


@skip_if_no_openai
async def test_openai_chat_fallback_single_tool_filters_tool_defs_without_allowed_tools(allow_model_requests: None):
    """A server that opted out of `allowed_tools` gets a no-forcing model's subset as filtered `tool_defs` and `auto`."""
    provider = OpenAIProvider(api_key='test-key', base_url='http://localhost:8000/v1')
    profile = OpenAIModelProfile(supports_forced_tool_choice=False, openai_chat_supports_allowed_tools=False)
    m = OpenAIChatModel('gpt-4o-mini', provider=provider, profile=profile)
    params = ModelRequestParameters(function_tools=[make_tool('tool_a'), make_tool('tool_b')], allow_text_output=True)

    tools, tool_choice = m._get_tool_choice(  # pyright: ignore[reportPrivateUsage]
        {'tool_choice': ToolOrOutput(function_tools=['tool_a'])}, params
    )
    assert tool_choice == 'auto'
    assert {t['function']['name'] for t in tools} == {'tool_a'}


@skip_if_no_openai
async def test_openai_chat_custom_base_url_keeps_allowed_tools(allow_model_requests: None):
    """`OpenAIProvider` sends `allowed_tools` through a custom `base_url` too, such as the Pydantic AI Gateway's."""
    provider = OpenAIProvider(api_key='test-key', base_url='http://localhost:8000/v1')
    m = OpenAIChatModel('gpt-4o-mini', provider=provider)
    params = ModelRequestParameters(
        function_tools=[make_tool('tool_a'), make_tool('tool_b'), make_tool('tool_c')], allow_text_output=False
    )

    tools, tool_choice = m._get_tool_choice({'tool_choice': ['tool_a', 'tool_b']}, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == (
        {
            'type': 'allowed_tools',
            'allowed_tools': {
                'mode': 'required',
                'tools': [
                    {'type': 'function', 'function': {'name': 'tool_a'}},
                    {'type': 'function', 'function': {'name': 'tool_b'}},
                ],
            },
        }
    )
    assert [t['function']['name'] for t in tools] == ['tool_a', 'tool_b', 'tool_c']


@skip_if_no_openai
async def test_openai_responses_fallback_single_tool_uses_allowed_tools(allow_model_requests: None):
    """`ToolOrOutput` single function tool on a no-forcing Responses model uses `allowed_tools` to preserve cache."""
    mock_client = MagicMock()
    provider = OpenAIProvider(openai_client=mock_client)
    profile = OpenAIModelProfile(supports_forced_tool_choice=False)
    m = OpenAIResponsesModel('gpt-4o-mini', provider=provider, profile=profile)
    params = ModelRequestParameters(function_tools=[make_tool('tool_a'), make_tool('tool_b')], allow_text_output=True)

    settings: OpenAIResponsesModelSettings = {'tool_choice': ToolOrOutput(function_tools=['tool_a'])}
    tools, tool_choice = m._get_responses_tool_choice(  # pyright: ignore[reportPrivateUsage]
        resolve_tool_choice(settings, params), settings, params
    )
    assert isinstance(tool_choice, dict)
    assert tool_choice['type'] == 'allowed_tools'
    assert tool_choice['mode'] == 'auto'
    assert tool_choice['tools'] == [{'type': 'function', 'name': 'tool_a'}]
    assert [(t['type'], t.get('name')) for t in tools] == [('function', 'tool_a'), ('function', 'tool_b')]


def thinking_conditional_profile() -> OpenAIModelProfile:
    """A DeepSeek-shaped profile: forcing is fine, but not while thinking is on, and thinking is the default."""
    return OpenAIModelProfile(
        supports_forced_tool_choice_with_thinking=False,
        thinking_enabled_by_default=True,
    )


@skip_if_no_openai
@pytest.mark.parametrize(
    'settings,thinking,expected_tool_choice',
    [
        pytest.param({}, None, 'auto', id='thinking_on_by_default'),
        pytest.param({'openai_reasoning_effort': 'none'}, None, 'required', id='effort_none'),
        pytest.param({'openai_reasoning_effort': 'high'}, None, 'auto', id='effort_high'),
        pytest.param({}, False, 'required', id='thinking_disabled'),
        pytest.param({}, 'low', 'auto', id='thinking_low'),
    ],
)
async def test_openai_chat_forcing_follows_thinking_state(
    allow_model_requests: None,
    settings: OpenAIChatModelSettings,
    thinking: ThinkingLevel | None,
    expected_tool_choice: str,
):
    """`supports_forced_tool_choice_with_thinking=False` is evaluated per request, not per model.

    DeepSeek's V4 models reject a forced tool choice only while thinking is on, so forcing must survive
    whenever the request turns thinking off.
    """
    m = OpenAIChatModel(
        'stub', provider=OpenAIProvider(openai_client=MagicMock()), profile=thinking_conditional_profile()
    )
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=False, thinking=thinking)

    _, tool_choice = m._get_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == expected_tool_choice


@skip_if_no_openai
@pytest.mark.parametrize(
    'thinking,expected_tool_choice',
    [pytest.param(None, 'auto', id='thinking_on'), pytest.param(False, 'required', id='thinking_off')],
)
async def test_openai_responses_forcing_follows_thinking_state(
    allow_model_requests: None, thinking: ThinkingLevel | None, expected_tool_choice: str
):
    """The Responses API path reads the same flag, since DeepSeek rejects forcing on both endpoints."""
    m = OpenAIResponsesModel(
        'stub', provider=OpenAIProvider(openai_client=MagicMock()), profile=thinking_conditional_profile()
    )
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=False, thinking=thinking)

    _, tool_choice = m._get_responses_tool_choice(resolve_tool_choice({}, params), {}, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == expected_tool_choice


@skip_if_no_openai
@pytest.mark.parametrize('tool_choice', ['required', ['tool_a']], ids=['required', 'list'])
async def test_openai_explicit_forcing_with_thinking_raises(allow_model_requests: None, tool_choice: ToolChoice):
    """An explicit forcing request can't be silently downgraded, so it raises while thinking is on."""
    m = OpenAIChatModel(
        'stub', provider=OpenAIProvider(openai_client=MagicMock()), profile=thinking_conditional_profile()
    )
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=True)
    settings: OpenAIChatModelSettings = {'tool_choice': tool_choice}

    with pytest.raises(UserError, match=r'does not support forcing tool use while thinking is enabled'):
        m._get_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]


@skip_if_no_openai
async def test_openai_tool_or_output_forcing_with_thinking_falls_back(allow_model_requests: None):
    """`ToolOrOutput` only forces because the output type rules out direct output, so like an output tool's
    forcing, it falls back to `'auto'` while thinking is on instead of raising."""
    m = OpenAIChatModel(
        'stub', provider=OpenAIProvider(openai_client=MagicMock()), profile=thinking_conditional_profile()
    )
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=False)
    settings: OpenAIChatModelSettings = {'tool_choice': ToolOrOutput(function_tools=['tool_a'])}

    _, tool_choice = m._get_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == 'auto'


@skip_if_no_openai
@pytest.mark.parametrize('tool_choice', ['required', ['tool_a']], ids=['required', 'list'])
async def test_openai_responses_explicit_forcing_with_thinking_raises(
    allow_model_requests: None, tool_choice: ToolChoice
):
    """An explicit forcing request can't be silently downgraded on the Responses API path either."""
    m = OpenAIResponsesModel(
        'stub', provider=OpenAIProvider(openai_client=MagicMock()), profile=thinking_conditional_profile()
    )
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=False)
    settings: OpenAIResponsesModelSettings = {'tool_choice': tool_choice}

    with pytest.raises(UserError, match=r'does not support forcing tool use while thinking is enabled'):
        m._get_responses_tool_choice(resolve_tool_choice(settings, params), settings, params)  # pyright: ignore[reportPrivateUsage]


@skip_if_no_openai
async def test_openai_tool_or_output_forcing_without_required_support_falls_back(allow_model_requests: None):
    """`ToolOrOutput` without direct output falls back to `'auto'` on models that don't support forcing."""
    m = OpenAIChatModel(
        'stub',
        provider=OpenAIProvider(openai_client=MagicMock()),
        profile=OpenAIModelProfile(supports_forced_tool_choice=False),
    )
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=False)
    settings: OpenAIChatModelSettings = {'tool_choice': ToolOrOutput(function_tools=['tool_a'])}

    _, tool_choice = m._get_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == 'auto'


# =============================================================================
# `supports_forced_tool_choice=False` on the adapters that map a resolved tool choice straight to the wire
# =============================================================================

# These replace the SDK method instead of using a cassette: the claim is about the arguments the adapter passes, and no
# model these providers serve turns the flag off by default, so there's no provider behavior to record.


class _RequestSent(Exception):
    """Stops the request once the SDK method has its arguments."""


@dataclass(frozen=True)
class Adapter:
    id: str
    build: Callable[[ModelProfile, AsyncMock, pytest.MonkeyPatch], Model]


def _groq(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = GroqModel('llama-3.3-70b-versatile', provider=GroqProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client.chat.completions, 'create', send)
    return model


def _huggingface(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    provider = HuggingFaceProvider(api_key='unused')
    model = HuggingFaceModel('meta-llama/Llama-3.3-70B-Instruct', provider=provider, profile=profile)
    # `chat.completions.create` is a read-only property returning `chat_completion`.
    monkeypatch.setattr(model.client, 'chat_completion', send)
    return model


def _mistral(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = MistralModel('mistral-large-latest', provider=MistralProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client.chat, 'complete_async', send)
    return model


def _cohere(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client, 'chat', send)
    return model


def _google(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = GoogleModel('gemini-3.5-flash', provider=GoogleProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client.aio.models, 'generate_content', send)
    return model


def _google_interactions(profile: ModelProfile, send: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Model:
    model = GoogleInteractionsModel('gemini-3.5-flash', provider=GoogleProvider(api_key='unused'), profile=profile)
    monkeypatch.setattr(model.client.aio.interactions, 'create', send)
    return model


ADAPTERS = [
    pytest.param(Adapter('groq', _groq), marks=skip_if_no_groq, id='groq'),
    pytest.param(Adapter('huggingface', _huggingface), marks=skip_if_no_huggingface, id='huggingface'),
    pytest.param(Adapter('mistral', _mistral), marks=skip_if_no_mistral, id='mistral'),
    pytest.param(Adapter('cohere', _cohere), marks=skip_if_no_cohere, id='cohere'),
    pytest.param(Adapter('google', _google), marks=skip_if_no_google, id='google'),
    pytest.param(
        Adapter('google-interactions', _google_interactions),
        marks=skip_if_no_google_interactions,
        id='google-interactions',
    ),
]


def _tool(name: str, kind: ToolDefinitionKind = 'function') -> ToolDefinition:
    return ToolDefinition(name=name, parameters_json_schema={'type': 'object', 'properties': {}}, kind=kind)


OUTPUT_TOOL_ONLY = ModelRequestParameters(
    output_mode='tool', output_tools=[_tool('final_result', 'output')], allow_text_output=False
)
FUNCTION_AND_OUTPUT_TOOLS = ModelRequestParameters(
    function_tools=[_tool('a'), _tool('b')],
    output_mode='tool',
    output_tools=[_tool('final_result', 'output')],
    allow_text_output=False,
)


class _Named(BaseModel):
    name: str


class _ChatTool(BaseModel):
    function: _Named


class _ChatRequest(BaseModel):
    """Groq, Hugging Face, Mistral and Cohere."""

    tool_choice: object
    tools: list[_ChatTool]


class _GoogleTool(BaseModel):
    function_declarations: list[_Named]


class _GoogleConfig(BaseModel):
    tool_config: dict[str, object]
    tools: list[_GoogleTool]


class _GoogleRequest(BaseModel):
    config: _GoogleConfig


class _InteractionsBody(BaseModel):
    generation_config: dict[str, object]
    tools: list[_Named]


class _InteractionsRequest(BaseModel):
    body: _InteractionsBody


class _Interactions(BaseModel):
    request: _InteractionsRequest


def _wire(adapter: str, kwargs: object) -> tuple[object, list[str]]:
    """The tool choice the SDK method was handed, and the names of the tools declared with it."""
    data = to_jsonable_python(kwargs, fallback=repr)
    if adapter == 'google':
        config = _GoogleRequest.model_validate(data).config
        return config.tool_config, [tool.name for group in config.tools for tool in group.function_declarations]
    if adapter == 'google-interactions':
        body = _Interactions.model_validate(data).request.body
        return body.generation_config['tool_choice'], [tool.name for tool in body.tools]
    request = _ChatRequest.model_validate(data)
    return request.tool_choice, [tool.function.name for tool in request.tools]


# Cohere has no 'auto' value: it leaves `tool_choice` out, which shows here as `'Ellipsis'`.
EXPECTED = snapshot(
    {
        'groq-output_tool-True': ('required', ['final_result']),
        'mistral-output_tool-True': ('any', ['final_result']),
        'cohere-output_tool-True': ('REQUIRED', ['final_result']),
        'google-output_tool-True': ({'function_calling_config': {'mode': 'ANY'}}, ['final_result']),
        'google-interactions-output_tool-True': ('any', ['final_result']),
        'groq-output_tool-False': ('auto', ['final_result']),
        'mistral-output_tool-False': ('auto', ['final_result']),
        'cohere-output_tool-False': ('Ellipsis', ['final_result']),
        'google-output_tool-False': ({'function_calling_config': {'mode': 'VALIDATED'}}, ['final_result']),
        'google-interactions-output_tool-False': ('validated', ['final_result']),
        'groq-tool_or_output-True': ('required', ['a', 'final_result']),
        'mistral-tool_or_output-True': ('any', ['a', 'final_result']),
        'cohere-tool_or_output-True': ('REQUIRED', ['a', 'final_result']),
        'google-tool_or_output-True': (
            {'function_calling_config': {'mode': 'ANY', 'allowed_function_names': ['a', 'final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'google-interactions-tool_or_output-True': (
            {'allowed_tools': {'mode': 'any', 'tools': ['a', 'final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'groq-tool_or_output-False': ('auto', ['a', 'final_result']),
        'mistral-tool_or_output-False': ('auto', ['a', 'final_result']),
        'cohere-tool_or_output-False': ('Ellipsis', ['a', 'final_result']),
        'google-tool_or_output-False': ({'function_calling_config': {'mode': 'VALIDATED'}}, ['a', 'final_result']),
        'google-interactions-tool_or_output-False': (
            {'allowed_tools': {'mode': 'validated', 'tools': ['a', 'final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'huggingface-output_tool-True': ('required', ['final_result']),
        'huggingface-output_tool-False': ('auto', ['final_result']),
        'huggingface-tool_or_output-True': ('required', ['a', 'final_result']),
        'huggingface-tool_or_output-False': ('auto', ['a', 'final_result']),
        'groq-none-True': ({'type': 'function', 'function': {'name': 'final_result'}}, ['a', 'b', 'final_result']),
        'huggingface-none-True': ({'function': {'name': 'final_result'}}, ['a', 'b', 'final_result']),
        'mistral-none-True': ({'function': {'name': 'final_result'}, 'type': 'function'}, ['a', 'b', 'final_result']),
        'cohere-none-True': ('REQUIRED', ['final_result']),
        'google-none-True': (
            {'function_calling_config': {'mode': 'ANY', 'allowed_function_names': ['final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'google-interactions-none-True': (
            {'allowed_tools': {'mode': 'any', 'tools': ['final_result']}},
            ['a', 'b', 'final_result'],
        ),
        'groq-none-False': ('auto', ['final_result']),
        'huggingface-none-False': ('auto', ['final_result']),
        'mistral-none-False': ('auto', ['final_result']),
        'cohere-none-False': ('Ellipsis', ['final_result']),
        'google-none-False': ({'function_calling_config': {'mode': 'VALIDATED'}}, ['final_result']),
        'google-interactions-none-False': (
            {'allowed_tools': {'mode': 'validated', 'tools': ['final_result']}},
            ['a', 'b', 'final_result'],
        ),
    }
)


async def _send(
    adapter: Adapter,
    monkeypatch: pytest.MonkeyPatch,
    settings: ModelSettings,
    params: ModelRequestParameters,
    *,
    supports_forcing: bool,
) -> object:
    send = AsyncMock(side_effect=_RequestSent)
    model = adapter.build(ModelProfile(supports_forced_tool_choice=supports_forcing), send, monkeypatch)
    with pytest.raises(_RequestSent):
        await model.request([ModelRequest.user_text_prompt('hi')], settings, params)
    send.assert_awaited_once()
    assert send.await_args is not None
    return send.await_args.kwargs


@pytest.mark.parametrize('adapter', ADAPTERS)
@pytest.mark.parametrize('supports_forcing', [True, False])
@pytest.mark.parametrize(
    'choice',
    ['output_tool', 'tool_or_output', 'none'],
    ids=['output_tool_forcing', 'tool_or_output_forcing', 'single_tool_forcing'],
)
async def test_resolved_forcing_follows_profile(
    allow_model_requests: None,
    monkeypatch: pytest.MonkeyPatch,
    adapter: Adapter,
    supports_forcing: bool,
    choice: Literal['output_tool', 'tool_or_output', 'none'],
):
    """A resolved forced choice follows `supports_forced_tool_choice`: forced when the flag is on, otherwise sent
    unforced but still restricted to the chosen tools.
    """
    if choice == 'output_tool':
        settings, params = ModelSettings(), OUTPUT_TOOL_ONLY
    elif choice == 'none':
        # Disabling function tools leaves the one output tool, which resolves to a forced choice by name.
        settings, params = ModelSettings(tool_choice='none'), FUNCTION_AND_OUTPUT_TOOLS
    else:
        settings, params = ModelSettings(tool_choice=ToolOrOutput(function_tools=['a'])), FUNCTION_AND_OUTPUT_TOOLS

    kwargs = await _send(adapter, monkeypatch, settings, params, supports_forcing=supports_forcing)

    assert _wire(adapter.id, kwargs) == EXPECTED[f'{adapter.id}-{choice}-{supports_forcing}']


@pytest.mark.parametrize('adapter', ADAPTERS)
@pytest.mark.parametrize('tool_choice', ['required', ['a']], ids=['required', 'named'])
async def test_explicit_forcing_raises(
    allow_model_requests: None,
    monkeypatch: pytest.MonkeyPatch,
    adapter: Adapter,
    tool_choice: Literal['required'] | list[str],
):
    send = AsyncMock(side_effect=_RequestSent)
    model = adapter.build(ModelProfile(supports_forced_tool_choice=False), send, monkeypatch)
    params = ModelRequestParameters(function_tools=[_tool('a'), _tool('b')])

    with pytest.raises(ModelFeatureUnsupportedError, match='does not support forcing tool use'):
        await model.request([ModelRequest.user_text_prompt('hi')], ModelSettings(tool_choice=tool_choice), params)

    send.assert_not_awaited()


@skip_if_no_openai
async def test_openai_responses_tool_or_output_forcing_without_required_support_falls_back(
    allow_model_requests: None,
):
    """`ToolOrOutput` without direct output falls back to `'auto'` on models that don't support forcing (Responses API)."""
    m = OpenAIResponsesModel(
        'stub',
        provider=OpenAIProvider(openai_client=MagicMock()),
        profile=OpenAIModelProfile(supports_forced_tool_choice=False),
    )
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=False)
    settings: OpenAIResponsesModelSettings = {'tool_choice': ToolOrOutput(function_tools=['tool_a'])}

    _, tool_choice = m._get_responses_tool_choice(resolve_tool_choice(settings, params), settings, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == 'auto'


@skip_if_no_openai
async def test_openai_explicit_forcing_without_thinking_allowed(allow_model_requests: None):
    """The same explicit request goes through once thinking is off."""
    m = OpenAIChatModel(
        'stub', provider=OpenAIProvider(openai_client=MagicMock()), profile=thinking_conditional_profile()
    )
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=True, thinking=False)
    settings: OpenAIChatModelSettings = {'tool_choice': 'required'}

    _, tool_choice = m._get_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == 'required'


@skip_if_no_xai
@pytest.mark.parametrize(
    'profile_fields,settings,thinking,expected_tool_choice',
    [
        pytest.param({}, {}, 'high', 'required', id='supported_while_thinking'),
        pytest.param({'supports_forced_tool_choice_with_thinking': False}, {}, 'high', 'auto', id='thinking_on'),
        pytest.param({'supports_forced_tool_choice_with_thinking': False}, {}, False, 'required', id='thinking_off'),
        pytest.param(
            {'supports_forced_tool_choice_with_thinking': False, 'thinking_enabled_by_default': True},
            {},
            None,
            'auto',
            id='thinking_on_by_default',
        ),
        pytest.param(
            {'supports_forced_tool_choice_with_thinking': False},
            {'xai_reasoning_effort': 'none'},
            'high',
            'required',
            id='reasoning_effort_none_overrides_thinking',
        ),
    ],
)
async def test_xai_forcing_follows_thinking_state(
    allow_model_requests: None,
    profile_fields: dict[str, bool],
    settings: XaiModelSettings,
    thinking: ThinkingLevel | None,
    expected_tool_choice: str,
):
    """xAI reads the shared `supports_forced_tool_choice_with_thinking` flag against the request's thinking state,
    in which `xai_reasoning_effort` takes precedence over unified thinking."""
    m = XaiModel('grok-4', provider=XaiProvider(xai_client=MagicMock()), profile=cast(GrokModelProfile, profile_fields))
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=False, thinking=thinking)

    _, tool_choice = m._get_tool_choice(settings, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == expected_tool_choice


@skip_if_no_xai
@pytest.mark.parametrize('tool_choice', ['required', ['tool_a']], ids=['required', 'list'])
async def test_xai_explicit_forcing_without_required_support_raises(
    allow_model_requests: None, tool_choice: ToolChoice
):
    """An explicit forcing `tool_choice` can't be silently downgraded on a model that can't force."""
    m = XaiModel(
        'grok-4',
        provider=XaiProvider(xai_client=MagicMock()),
        profile=GrokModelProfile(supports_forced_tool_choice=False),
    )
    params = ModelRequestParameters(function_tools=[make_tool('tool_a'), make_tool('tool_b')], allow_text_output=True)

    with pytest.raises(UserError, match='This model does not support forcing tool use'):
        m._get_tool_choice({'tool_choice': tool_choice}, params)  # pyright: ignore[reportPrivateUsage]


@skip_if_no_xai
async def test_xai_empty_tool_choice_without_required_support_is_not_forcing(allow_model_requests: None):
    """`tool_choice=[]` turns function tools off rather than forcing a call, so it doesn't raise."""
    m = XaiModel(
        'grok-4',
        provider=XaiProvider(xai_client=MagicMock()),
        profile=GrokModelProfile(supports_forced_tool_choice=False),
    )
    params = ModelRequestParameters(
        function_tools=[make_tool('tool_a')], output_tools=[make_tool('final_result')], allow_text_output=False
    )

    tool_defs, tool_choice = m._get_tool_choice({'tool_choice': []}, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == 'auto'
    assert set(tool_defs) == {'final_result'}


@skip_if_no_xai
async def test_xai_required_with_no_text_output_and_supported(allow_model_requests: None):
    """Required mode used when text output disabled and profile supports it."""
    mock_client = MagicMock()
    provider = XaiProvider(xai_client=mock_client)
    profile = GrokModelProfile(supports_forced_tool_choice=True)
    m = XaiModel('grok-3-fast', provider=provider, profile=profile)
    params = ModelRequestParameters(function_tools=[make_tool('tool_a')], allow_text_output=False)

    _, tool_choice = m._get_tool_choice({}, params)  # pyright: ignore[reportPrivateUsage]
    assert tool_choice == 'required'

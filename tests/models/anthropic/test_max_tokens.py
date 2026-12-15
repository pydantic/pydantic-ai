"""Tests for the `max_tokens` Anthropic receives, and the thinking budget that has to fit under it."""

from __future__ import annotations as _annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from pydantic_ai import Agent, ModelHTTPError
from pydantic_ai.profiles import ModelProfile

from ...conftest import RequestCapture, try_import
from ..test_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

with try_import() as imports_successful:
    from anthropic import AsyncAnthropic, AsyncAnthropicFoundry
    from anthropic.types.beta import BetaTextBlock, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.profiles.anthropic import AnthropicModelProfile
    from pydantic_ai.providers.anthropic import AnthropicProvider

if TYPE_CHECKING:
    ANTHROPIC_MODEL_FIXTURE = Callable[..., AnthropicModel]

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
    pytest.mark.vcr,
]


@dataclass(frozen=True)
class MaxTokensCase:
    model_name: str
    model_settings: AnthropicModelSettings
    thinking: dict[str, object] | None
    max_tokens: int
    streamed: bool = False


MAX_TOKENS_CASES = {
    # The model's maximum output is above the SDK's non-streaming limit, so `run()` streams the request.
    'no-thinking': MaxTokensCase('claude-sonnet-4-5', {}, None, 64_000, streamed=True),
    # Thinks by default, and adaptive thinking has no budget.
    'default-thinking': MaxTokensCase('claude-opus-5', {}, None, 128_000, streamed=True),
    'unified-adaptive': MaxTokensCase(
        'claude-sonnet-5-5', {'thinking': 'high'}, {'type': 'adaptive', 'display': 'summarized'}, 128_000, streamed=True
    ),
    'unified-extended': MaxTokensCase(
        'claude-sonnet-4-5',
        {'thinking': 'high'},
        {'type': 'enabled', 'budget_tokens': 16384, 'display': 'summarized'},
        64_000,
        streamed=True,
    ),
    # With a custom timeout the SDK doesn't require streaming, so `AnthropicModel` streams the default itself.
    'custom-timeout': MaxTokensCase('claude-sonnet-5-5', {'timeout': 120}, None, 128_000, streamed=True),
    'explicit-max-tokens': MaxTokensCase(
        'claude-sonnet-4-5',
        {'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 4096}, 'max_tokens': 15000},
        {'type': 'enabled', 'budget_tokens': 4096},
        15000,
    ),
    # Anthropic rejects a `max_tokens` above the model's maximum output with a 400, so it's lowered to the maximum.
    'explicit-above-maximum': MaxTokensCase('claude-haiku-4-5', {'max_tokens': 100_000}, None, 64_000, streamed=True),
}


@pytest.mark.parametrize('case', MAX_TOKENS_CASES.values(), ids=MAX_TOKENS_CASES.keys())
async def test_default_max_tokens(
    allow_model_requests: None,
    anthropic_model: ANTHROPIC_MODEL_FIXTURE,
    request_capture: RequestCapture,
    case: MaxTokensCase,
) -> None:
    """Without `max_tokens`, Anthropic gets the model's maximum output, as APIs where the output limit is optional do.

    Anthropic requires `max_tokens` and counts thinking toward it, including the adaptive thinking current models do
    by default. The SDK refuses a non-streaming request above about 21,000 tokens, so `run()` streams it instead. An
    explicit `max_tokens` is sent as is, up to the model's maximum output.
    """
    agent = Agent(anthropic_model(case.model_name, capture=True))
    result = await agent.run('What is 17 * 23? Answer with just the number.', model_settings=case.model_settings)

    assert result.output == '391'
    body = request_capture.body('/v1/messages')
    assert (body.get('thinking'), body['max_tokens'], body.get('stream', False)) == (
        case.thinking,
        case.max_tokens,
        case.streamed,
    )


@pytest.mark.parametrize(
    ('model_name', 'model_settings', 'max_tokens'),
    [
        pytest.param('claude-sonnet-4-20250514', {}, 4096, id='sonnet-4'),
        pytest.param('us.anthropic.claude-sonnet-4-20250514-v1:0', {}, 4096, id='bedrock-sonnet-4'),
        pytest.param('claude-opus-4-1@20250805', {}, 4096, id='vertex-opus-4-1'),
        pytest.param('claude-sonnet-4-20250514', {'thinking': 'high'}, 16384 + 4096, id='sonnet-4-extended-thinking'),
        pytest.param('claude-unknown', {}, 16384, id='unknown-model'),
        pytest.param(
            'claude-unknown',
            {'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 16000}},
            16000 + 4096,
            id='unknown-model-extended-thinking',
        ),
        pytest.param('us.anthropic.claude-haiku-4-5-20251001-v1:0', {}, 64_000, id='bedrock-haiku-4-5'),
    ],
)
async def test_default_max_tokens_without_a_known_safe_maximum(
    allow_model_requests: None, model_name: str, model_settings: AnthropicModelSettings, max_tokens: int
) -> None:
    """Models older than Claude Sonnet 4.5 keep 4096, and models with an unknown maximum output get 16384.

    Older models answer a request whose input plus `max_tokens` exceeds the context window with a 400 (Bedrock's
    `claude-sonnet-4-20250514` rejects 192K input tokens plus 16384, and accepts 192K plus 4096), so a higher default
    would break conversations close to the window. An extended thinking budget raises either default to leave 4096
    beyond it. This is mocked because the older models can't be recorded anymore: the Anthropic API has retired them,
    and Bedrock only serves them to accounts that used them recently.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='391', type='text')], BetaUsage(input_tokens=5, output_tokens=2))
    )
    agent = Agent(AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=mock_client)))
    await agent.run('What is 17 * 23?', model_settings=model_settings)

    assert get_mock_chat_completion_kwargs(mock_client)[0]['max_tokens'] == max_tokens


@pytest.mark.parametrize(
    ('model_settings', 'default_headers'),
    [
        pytest.param({'anthropic_betas': ['output-300k-2026-03-24']}, {}, id='anthropic_betas'),
        pytest.param(
            {'extra_headers': {'anthropic-beta': 'files-api-2025-04-14, output-300k-2026-03-24'}}, {}, id='header'
        ),
        pytest.param({'extra_headers': {'Anthropic-Beta': 'output-300k-2026-03-24'}}, {}, id='header-capitalized'),
        pytest.param({'extra_headers': {'ANTHROPIC-BETA': 'output-300k-2026-03-24'}}, {}, id='header-uppercase'),
        pytest.param({}, {'anthropic-beta': 'output-300k-2026-03-24'}, id='client-default-header'),
    ],
)
async def test_max_tokens_is_left_alone_with_an_output_extending_beta(
    allow_model_requests: None, model_settings: AnthropicModelSettings, default_headers: dict[str, str]
) -> None:
    """A beta like `output-300k-2026-03-24`, for Message Batches, raises the maximum output, so it isn't capped.

    That holds wherever the request gets the beta from: the setting, its `anthropic-beta` header in any spelling, or
    the client's `default_headers`. A mock, since the beta is documented for Message Batches only, so it checks the
    request this builds rather than one the Messages API answers.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='391', type='text')], BetaUsage(input_tokens=5, output_tokens=2))
    )
    mock_client.default_headers.update(default_headers)
    agent = Agent(AnthropicModel('claude-sonnet-4-6', provider=AnthropicProvider(anthropic_client=mock_client)))
    await agent.run('What is 17 * 23?', model_settings={**model_settings, 'max_tokens': 300_000})

    kwargs = get_mock_chat_completion_kwargs(mock_client)[0]
    assert kwargs['max_tokens'] == 300_000
    assert 'output-300k-2026-03-24' in kwargs['betas']


@pytest.mark.parametrize(
    ('max_tokens', 'budget_tokens'),
    [
        pytest.param(16000, 11904, id='below-budget'),
        pytest.param(3000, 1024, id='minimum-budget'),
        # `high` maps to 16384. Anthropic accepts 16385 as is, so only a `max_tokens` it rejects lowers the budget,
        # even though that gives 16384 a smaller budget than 16385 gets.
        pytest.param(16384, 12288, id='equal-to-budget'),
        pytest.param(16385, 16384, id='one-above-budget'),
    ],
)
async def test_unified_thinking_budget_fits_explicit_max_tokens(
    allow_model_requests: None,
    anthropic_model: ANTHROPIC_MODEL_FIXTURE,
    request_capture: RequestCapture,
    max_tokens: int,
    budget_tokens: int,
) -> None:
    """Anthropic rejects a `budget_tokens` that isn't below `max_tokens`, so the budget unified `thinking` picks fits."""
    agent = Agent(anthropic_model('claude-haiku-4-5', capture=True))
    result = await agent.run(
        'What is 17 * 23? Answer with just the number.',
        model_settings={'thinking': 'high', 'max_tokens': max_tokens},
    )

    assert '391' in result.output
    body = request_capture.body('/v1/messages')
    assert (body['thinking'], body['max_tokens']) == (
        {'type': 'enabled', 'budget_tokens': budget_tokens, 'display': 'summarized'},
        max_tokens,
    )


async def test_unified_thinking_budget_is_kept_with_interleaved_thinking(
    allow_model_requests: None, anthropic_model: ANTHROPIC_MODEL_FIXTURE, request_capture: RequestCapture
) -> None:
    """With interleaved thinking, Anthropic accepts a budget above `max_tokens`, so it isn't lowered."""
    agent = Agent(anthropic_model('claude-haiku-4-5', capture=True))
    result = await agent.run(
        'What is 17 * 23? Answer with just the number.',
        model_settings=AnthropicModelSettings(
            thinking='high', max_tokens=16000, anthropic_betas=['interleaved-thinking-2025-05-14']
        ),
    )

    assert '391' in result.output
    body = request_capture.body('/v1/messages')
    assert (body['thinking'], body['max_tokens']) == (
        {'type': 'enabled', 'budget_tokens': 16384, 'display': 'summarized'},
        16000,
    )
    assert 'interleaved-thinking-2025-05-14' in request_capture.headers[0]['anthropic-beta']


@pytest.mark.parametrize(
    ('model_settings', 'thinking'),
    [
        pytest.param(
            {'thinking': 'high', 'max_tokens': 1024},
            {'type': 'enabled', 'budget_tokens': 16384, 'display': 'summarized'},
            id='no-room-for-minimum',
        ),
        pytest.param(
            {'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 16384}, 'max_tokens': 16000},
            {'type': 'enabled', 'budget_tokens': 16384},
            id='explicit-budget',
        ),
    ],
)
async def test_thinking_budget_is_sent_as_is_and_rejected(
    allow_model_requests: None,
    anthropic_model: ANTHROPIC_MODEL_FIXTURE,
    request_capture: RequestCapture,
    model_settings: AnthropicModelSettings,
    thinking: dict[str, object],
) -> None:
    """A `max_tokens` with no room for the minimum budget, or a budget the user set, is left for Anthropic to reject."""
    agent = Agent(anthropic_model('claude-haiku-4-5', capture=True))
    with pytest.raises(ModelHTTPError, match=r'must be greater than `thinking\.budget_tokens`'):
        await agent.run('What is 17 * 23?', model_settings=model_settings)

    assert request_capture.body('/v1/messages')['thinking'] == thinking


@pytest.mark.parametrize(
    ('model_name', 'client_type', 'fits'),
    [
        pytest.param('claude-haiku-4-5', 'AsyncAnthropic', True, id='claude-api'),
        pytest.param('claude-haiku-4-5', 'AsyncAnthropicFoundry', False, id='foundry'),
        pytest.param('not-claude', 'AsyncAnthropic', False, id='other-model'),
    ],
)
def test_thinking_budget_is_fitted_only_where_the_rejection_is_verified(
    model_name: str, client_type: str, fits: bool
) -> None:
    """Other clients and models keep the budget unified `thinking` maps to, as the rejection is unverified there.

    This reads the profile, since there are no Foundry credentials to record with.
    """
    client_class = AsyncAnthropicFoundry if client_type == 'AsyncAnthropicFoundry' else AsyncAnthropic
    client = client_class(api_key='test', base_url='https://example.com')
    model = AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=client))

    assert model.profile.get('anthropic_fits_thinking_budget_to_max_tokens') is fits


def test_thinking_budget_fitting_provider_profile_wins() -> None:
    """A provider that sets the flag wins over the client-class default.

    This reads the profile, as the request an unfitted budget produces is recorded below.
    """

    class UnfittedProvider(AnthropicProvider):
        @staticmethod
        def model_profile(model_name: str) -> ModelProfile | None:
            return AnthropicModelProfile(anthropic_fits_thinking_budget_to_max_tokens=False)

    client = AsyncAnthropic(api_key='test', base_url='https://example.com')
    model = AnthropicModel('claude-haiku-4-5', provider=UnfittedProvider(anthropic_client=client))

    assert model.profile.get('anthropic_fits_thinking_budget_to_max_tokens') is False


async def test_thinking_budget_is_sent_as_is_when_not_fitted(
    allow_model_requests: None, anthropic_model: ANTHROPIC_MODEL_FIXTURE, request_capture: RequestCapture
) -> None:
    """A model the rejection isn't verified on sends the budget unified `thinking` maps to."""
    agent = Agent(anthropic_model('not-claude', capture=True))
    with pytest.raises(ModelHTTPError):
        await agent.run('What is 17 * 23?', model_settings={'thinking': 'high', 'max_tokens': 16000})

    assert request_capture.body('/v1/messages')['thinking'] == {
        'type': 'enabled',
        'budget_tokens': 16384,
        'display': 'summarized',
    }


async def test_adaptive_thinking_has_no_budget_to_fit(
    allow_model_requests: None, anthropic_model: ANTHROPIC_MODEL_FIXTURE, request_capture: RequestCapture
) -> None:
    """Adaptive thinking has no `budget_tokens`, so an explicit `max_tokens` changes nothing about it."""
    agent = Agent(anthropic_model('claude-sonnet-5-5', capture=True))
    result = await agent.run(
        'What is 17 * 23? Answer with just the number.', model_settings={'thinking': 'high', 'max_tokens': 16000}
    )

    assert '391' in result.output
    body = request_capture.body('/v1/messages')
    assert (body['thinking'], body['max_tokens']) == ({'type': 'adaptive', 'display': 'summarized'}, 16000)

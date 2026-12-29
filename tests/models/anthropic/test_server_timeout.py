"""A response that Anthropic's server timeout ended is an error finish, which keeps the raw stop reason.

Unit test with a mock client: only a Resumable Messages request that reaches its server timeout gets `server_timeout`, so a
recording would have to run that long.
"""

from __future__ import annotations as _annotations

import pytest

from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters

from ...conftest import try_import
from ..mock_anthropic import MockAnthropic

with try_import() as imports_successful:
    from anthropic.types.beta import BetaMessage, BetaTextBlock, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='anthropic not installed')


async def test_server_timeout_is_an_error_finish(allow_model_requests: None):
    """`anthropic` lists the stop reason from 2.25, so the mock message is built with `model_construct`, the same
    non-validating parse the SDK applies to responses.
    """
    mock_client = MockAnthropic.create_mock(
        BetaMessage.model_construct(
            id='msg_server_timeout',
            content=[BetaTextBlock(text='The first half', type='text')],
            model='claude-opus-5-6',
            role='assistant',
            stop_reason='server_timeout',
            stop_sequence=None,
            type='message',
            usage=BetaUsage(input_tokens=8, output_tokens=3),
        )
    )
    model = AnthropicModel('claude-opus-5-6', provider=AnthropicProvider(anthropic_client=mock_client))

    response = await model.request(
        [ModelRequest(parts=[UserPromptPart('Write a long story.')])], {}, ModelRequestParameters()
    )

    assert response.finish_reason == 'error'
    assert response.provider_details == {'finish_reason': 'server_timeout'}

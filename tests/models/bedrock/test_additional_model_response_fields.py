"""Fields requested through `bedrock_additional_model_response_fields_paths` reach `provider_details`.

The `test_bedrock_additional_model_response_fields_*` tests are VCR tests: they record what Bedrock
actually returns for a `/stop_sequence` path on both the `Converse` and `ConverseStream` paths.

The gateway-filtering test is synthetic, not a VCR test, because real Bedrock never emits the gateway's
cost blocks (`logfire_ai_gateway`, `pydantic_ai_gateway`) — only the Pydantic AI Gateway injects them into
`additionalModelResponseFields`, and no cassette can record Bedrock producing them. Those cases therefore
use a stubbed client; the real-botocore versions live in
`tests/providers/test_gateway_cost.py::test_gateway_reported_cost_bedrock_stream`.
"""

from __future__ import annotations as _annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.profiles import DEFAULT_PROFILE
from pydantic_ai.providers import Provider

from ...conftest import try_import

with try_import() as imports_successful:
    from botocore.hooks import HierarchicalEmitter

    from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings
    from pydantic_ai.providers.bedrock import BedrockProvider

pytestmark = [
    pytest.mark.vcr,
    pytest.mark.skipif(not imports_successful(), reason='bedrock not installed'),
]

_HAIKU_5_5 = 'global.anthropic.claude-haiku-5-5'
_SETTINGS = BedrockModelSettings(
    stop_sequences=['four'],
    bedrock_additional_model_response_fields_paths=['/stop_sequence'],
)
_PROMPT = 'Count to five. Reply with exactly: one two three four five'
_EXPECTED_DETAILS = {
    'finish_reason': 'stop_sequence',
    'additional_model_response_fields': {'stop_sequence': 'four'},
}


async def test_bedrock_additional_model_response_fields_returned(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """`agent.run` (Converse) exposes the requested stop sequence in `provider_details`."""
    model = BedrockConverseModel(_HAIKU_5_5, provider=bedrock_provider)
    agent = Agent(model, model_settings=_SETTINGS)
    result = await agent.run(_PROMPT)
    assert result.response.provider_details == _EXPECTED_DETAILS


async def test_bedrock_additional_model_response_fields_returned_streamed(
    allow_model_requests: None, bedrock_provider: BedrockProvider
):
    """`agent.run_stream` (ConverseStream) exposes the requested stop sequence in `provider_details`."""
    model = BedrockConverseModel(_HAIKU_5_5, provider=bedrock_provider)
    agent = Agent(model, model_settings=_SETTINGS)
    async with agent.run_stream(_PROMPT) as result:
        assert await result.get_output()
    assert result.response.provider_details == _EXPECTED_DETAILS


class _FakeEventStream:
    """Event stream returned by `converse_stream`, exposing the `close()` botocore streams have."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._events)

    def close(self) -> None:
        pass


class _GatewayFieldsClient:
    """Bedrock client returning the given `additionalModelResponseFields` from both paths."""

    def __init__(self, fields: Any) -> None:
        self.meta = SimpleNamespace(endpoint_url='https://bedrock.stub', events=HierarchicalEmitter())
        self._fields = fields

    def converse(self, **_: Any) -> Any:
        return {
            'output': {'message': {'role': 'assistant', 'content': [{'text': 'one two three'}]}},
            'stopReason': 'stop_sequence',
            'usage': {'inputTokens': 5, 'outputTokens': 3, 'totalTokens': 8},
            'additionalModelResponseFields': self._fields,
        }

    def converse_stream(self, **_: Any) -> Any:
        events = [
            {'messageStart': {'role': 'assistant'}},
            {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'one two three'}}},
            {'contentBlockStop': {'contentBlockIndex': 0}},
            {
                'messageStop': {
                    'stopReason': 'stop_sequence',
                    'additionalModelResponseFields': self._fields,
                }
            },
            {
                'metadata': {
                    'usage': {'inputTokens': 5, 'outputTokens': 3, 'totalTokens': 8},
                    'metrics': {'latencyMs': 1},
                }
            },
        ]
        return {'stream': _FakeEventStream(events)}


class _GatewayFieldsProvider(Provider[Any]):
    """Provider backed by the stubbed gateway-fields client."""

    def __init__(self, client: _GatewayFieldsClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return 'bedrock-stub'

    @property
    def base_url(self) -> str:
        return 'https://bedrock.stub'

    @property
    def client(self) -> _GatewayFieldsClient:
        return self._client

    @staticmethod
    def model_profile(model_name: str):
        return DEFAULT_PROFILE


def _gateway_fields_model(fields: Any) -> BedrockConverseModel:
    return BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0', provider=_GatewayFieldsProvider(_GatewayFieldsClient(fields))
    )


async def _stream_details(model: BedrockConverseModel) -> Any:
    async with model.request_stream(
        [ModelRequest.user_text_prompt(_PROMPT)], _SETTINGS, ModelRequestParameters()
    ) as stream:
        async for _ in stream:
            pass
    return stream.provider_details


async def test_bedrock_additional_model_response_fields_gateway_blocks_filtered(allow_model_requests: None):
    """Gateway cost blocks in the same dict are consumed as cost, not exposed — on both paths."""
    mixed = {
        'stop_sequence': 'four',
        'logfire_ai_gateway': {'cost': '0.5'},
        'pydantic_ai_gateway': {'cost_estimate': '0.25'},
    }
    assert await _stream_details(_gateway_fields_model(mixed)) == _EXPECTED_DETAILS

    gateway_only_stream = _gateway_fields_model({'logfire_ai_gateway': {'cost': '0.5'}})
    assert await _stream_details(gateway_only_stream) == {'finish_reason': 'stop_sequence'}

    gateway_only_converse = _gateway_fields_model({'pydantic_ai_gateway': {'cost_estimate': '0.25'}})
    response = await gateway_only_converse.request(
        [ModelRequest.user_text_prompt(_PROMPT)], _SETTINGS, ModelRequestParameters()
    )
    assert response.provider_details == {'finish_reason': 'stop_sequence'}

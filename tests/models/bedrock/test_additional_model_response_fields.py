"""Fields requested through `bedrock_additional_model_response_fields_paths` reach `provider_details`.

No recorded stream cassette exists for this response field: no current model on the vaulted AWS account
returns it on a stream (Haiku 5.5 is not enabled there — `AccessDeniedException` — and Mistral Large 3
rejects `stop_sequences`). The stream wire shape is verified from the AWS API reference instead:
`ConverseStream` returns requested fields in `additionalModelResponseFields`, carried by the `messageStop`
event's `MessageStopEvent.additionalModelResponseFields` (JSON value) — see
https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStream.html and
https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_MessageStopEvent.html

The synthetic-event test below feeds events in exactly that shape. It is synthetic rather than a VCR test
for a second reason too: real Bedrock never emits the gateway's cost blocks (`logfire_ai_gateway`,
`pydantic_ai_gateway`) — only the Pydantic AI Gateway injects them into `additionalModelResponseFields`,
and no cassette can record Bedrock producing them. The real-botocore versions of the gateway cases live in
`tests/providers/test_gateway_cost.py::test_gateway_reported_cost_bedrock_stream`.
"""

from __future__ import annotations as _annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.profiles import DEFAULT_PROFILE
from pydantic_ai.providers import Provider

from ...conftest import try_import

with try_import() as imports_successful:
    from botocore.hooks import HierarchicalEmitter

    from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings

pytestmark = pytest.mark.skipif(not imports_successful(), reason='bedrock not installed')


def _settings() -> BedrockModelSettings:
    return BedrockModelSettings(
        stop_sequences=['four'],
        bedrock_additional_model_response_fields_paths=['/stop_sequence'],
    )


_PROMPT = 'Count to five. Reply with exactly: one two three four five'
_EXPECTED_DETAILS = {
    'finish_reason': 'stop_sequence',
    'additional_model_response_fields': {'stop_sequence': 'four'},
}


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
            # Per the AWS API reference, `MessageStopEvent` carries `additionalModelResponseFields`:
            # https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_MessageStopEvent.html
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
    def base_url(self) -> str:  # pragma: lax no cover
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
        [ModelRequest.user_text_prompt(_PROMPT)], _settings(), ModelRequestParameters()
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
        [ModelRequest.user_text_prompt(_PROMPT)], _settings(), ModelRequestParameters()
    )
    assert response.provider_details == {'finish_reason': 'stop_sequence'}

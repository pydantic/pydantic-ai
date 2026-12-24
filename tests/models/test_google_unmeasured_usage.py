import json
from decimal import Decimal

import pytest
from httpx2 import AsyncClient, MockTransport, Request, Response

from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai_harness.spend_limits import Budget, InMemorySpendStore, SpendLimits, UnpricedModelError

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize('usage_metadata', [None, {'totalTokenCount': 4200}, {}])
@pytest.mark.parametrize('stream', [False, True])
async def test_unmeasurable_google_usage_metadata_is_not_billed_as_zero(usage_metadata: dict | None, stream: bool):
    """Usage metadata without split token counts must not be treated as a measured $0 request."""
    payload: dict = {
        'responseId': 'resp-1',
        'modelVersion': 'gemini-3.8-flash',
        'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'hello'}]}, 'finishReason': 'STOP'}],
    }
    if usage_metadata is not None:
        payload['usageMetadata'] = usage_metadata

    def handler(request: Request) -> Response:
        if stream:
            sse = f'data: {json.dumps(payload)}\n\n'.encode()
            return Response(200, content=sse, headers={'content-type': 'text/event-stream'})
        return Response(200, json=payload)

    async with AsyncClient(transport=MockTransport(handler), timeout=60) as http_client:
        model = GoogleModel(
            'gemini-3.8-flash',
            provider=GoogleProvider(api_key='test-key', http_client=http_client, base_url='http://localhost'),
        )
        limits = SpendLimits(
            budgets=[Budget(name='cap', usd=10)],
            store=InMemorySpendStore(),
            on_unpriced='raise',
        )
        with pytest.raises(UnpricedModelError):
            if stream:
                async with Agent(model, capabilities=[limits]).run_stream('hi') as result:
                    await result.get_output()
                    assert result.usage.unmeasured_requests == 1
            else:
                await Agent(model, capabilities=[limits]).run('hi')
        spent = (await limits.status())[0].spent
        assert spent.unpriced_requests == 1
        assert spent.usd == Decimal('0')


@pytest.mark.parametrize('stream', [False, True])
async def test_measurable_google_usage_metadata_still_bills(stream: bool):
    """Usage metadata with split token counts continues to be billed normally."""
    payload = {
        'responseId': 'resp-1',
        'modelVersion': 'gemini-3.8-flash',
        'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'hello'}]}, 'finishReason': 'STOP'}],
        'usageMetadata': {'promptTokenCount': 10, 'candidatesTokenCount': 5, 'totalTokenCount': 15},
    }

    def handler(request: Request) -> Response:
        if stream:
            sse = f'data: {json.dumps(payload)}\n\n'.encode()
            return Response(200, content=sse, headers={'content-type': 'text/event-stream'})
        return Response(200, json=payload)

    async with AsyncClient(transport=MockTransport(handler), timeout=60) as http_client:
        model = GoogleModel(
            'gemini-3.8-flash',
            provider=GoogleProvider(api_key='test-key', http_client=http_client, base_url='http://localhost'),
        )
        limits = SpendLimits(
            budgets=[Budget(name='cap', usd=10)],
            store=InMemorySpendStore(),
            on_unpriced='raise',
        )
        if stream:
            async with Agent(model, capabilities=[limits]).run_stream('hi') as result:
                await result.get_output()
                usage = result.usage
        else:
            usage = (await Agent(model, capabilities=[limits]).run('hi')).usage
        assert usage.input_tokens == 10
        assert usage.output_tokens == 5
        assert usage.requests == 1
        assert (await limits.status())[0].spent.usd > Decimal('0')

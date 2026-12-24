"""Undated synthetic requests must not put the `openai_previous_response_id='auto'` chain at risk.

`_capability_loads.py` builds `ModelRequest`s without a `timestamp`, and the content
`models/__init__.py` renders onto them (`_insert_inline_announcement` and
`_restate_instructions_after_compaction`) used to fall back to the wall clock, so the rendered
`history_digest` changed between turns and `auto` dropped `previous_response_id`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionThreshold, NativeCompaction
from pydantic_ai.messages import CompactionSurvival, DataCapabilityPart, OperatorSource
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = [pytest.mark.anyio]


@dataclass
class CustomNotePart(
    DataCapabilityPart[str],
    namespace='demo',
    name='note',
    tag='note',
    compaction_survival=CompactionSurvival(keep_latest_by=()),
):
    pass


class EmitOnce(AbstractCapability[Any]):
    emitted: bool = False

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if not self.emitted:
            self.emitted = True
            ctx.enqueue(CustomNotePart(content='Persistent context.', source=OperatorSource()))
        return request_context


def _responses_payload(n: int) -> dict[str, Any]:
    output: list[dict[str, Any]]
    if n <= 2:
        output = [{'id': f'fc_{n}', 'type': 'function_call', 'call_id': f'call_{n}', 'name': 'ping', 'arguments': '{}'}]
        input_tokens = 500 if n == 1 else 100
    else:
        output = [
            {
                'id': f'msg_{n}',
                'type': 'message',
                'role': 'assistant',
                'status': 'completed',
                'content': [{'type': 'output_text', 'text': 'done', 'annotations': []}],
            }
        ]
        input_tokens = 100
    return {
        'id': f'resp_{n}',
        'object': 'response',
        'created_at': 1700000000,
        'model': 'gpt-6.2-astra',
        'status': 'completed',
        'output': output,
        'usage': {
            'input_tokens': input_tokens,
            'input_tokens_details': {'cached_tokens': 0},
            'output_tokens': 10,
            'output_tokens_details': {'reasoning_tokens': 0},
            'total_tokens': input_tokens + 10,
        },
    }


async def test_undated_request_keeps_openai_chain(allow_model_requests: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synthetic undated request after native compaction keeps the `auto` chain."""
    bodies: list[dict[str, Any]] = []
    responses = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal responses
        bodies.append(json.loads(request.content))
        if request.url.path.endswith('/compact'):
            return httpx2.Response(
                200,
                json={
                    'id': 'cmp_1',
                    'object': 'response.compaction',
                    'created_at': 1700000000,
                    'output': [{'id': 'ci_1', 'type': 'compaction', 'encrypted_content': 'enc_blob'}],
                    'usage': {'input_tokens': 500, 'output_tokens': 50, 'total_tokens': 550},
                },
            )
        responses += 1
        return httpx2.Response(200, json=_responses_payload(responses))

    # Advance on every read, so any wall-clock fallback renders differently on each turn.
    now = datetime(2026, 1, 1, tzinfo=UTC)

    def fake_now_utc() -> datetime:
        nonlocal now
        now += timedelta(seconds=1)
        return now

    monkeypatch.setattr('pydantic_ai._utils.now_utc', fake_now_utc)

    client = AsyncOpenAI(api_key='test', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    model = OpenAIResponsesModel('gpt-6.2-astra', provider=OpenAIProvider(openai_client=client))
    agent = Agent(
        model,
        instructions='Be brief.',
        model_settings=OpenAIResponsesModelSettings(openai_previous_response_id='auto'),
        capabilities=[EmitOnce(), CompactionThreshold(tokens=200), NativeCompaction()],
    )

    @agent.tool_plain
    async def ping() -> str:
        return 'pong'

    await agent.run('start')

    # The last turn continues the server-side chain instead of resending the post-compaction history.
    assert bodies[-1].get('previous_response_id') == 'resp_2'

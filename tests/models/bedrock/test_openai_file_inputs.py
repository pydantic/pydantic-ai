"""Tests for how Bedrock Converse sends files to the OpenAI GPT models.

Their AWS model cards say Converse rejects `document` blocks and an `image` inside a `toolResult`.
"""

from __future__ import annotations as _annotations

import io
import json
import os
from collections.abc import Iterator
from contextlib import nullcontext
from typing import Any

import pytest

from pydantic_ai import Agent, BinaryContent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.providers.gateway import gateway_provider

from ..._inline_snapshot import snapshot
from ...conftest import IsStr, try_import

with try_import() as imports_successful:
    from botocore.awsrequest import AWSPreparedRequest, AWSResponse, HTTPHeaders
    from urllib3 import HTTPResponse

    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

pytestmark = [pytest.mark.skipif(not imports_successful(), reason='bedrock not installed'), pytest.mark.vcr]


@pytest.mark.parametrize(
    'via_gateway',
    [
        False,
        pytest.param(
            True,
            marks=[
                pytest.mark.vcr(additional_matchers=['body']),
                pytest.mark.moves_cache_prefix(reason='the prompt-document run starts a new conversation'),
            ],
        ),
    ],
    ids=['bedrock', 'gateway'],
)
async def test_bedrock_openai_converse_file_inputs(
    allow_model_requests: None, gateway_api_key: str | None, via_gateway: bool
):
    """GPT-5.6, GPT-6, GPT-6.1 and GPT-6.2 on Converse get a tool's image after the `toolResult`, and a tool's document as a note.

    Their AWS model cards say Converse rejects `document` blocks and an `image` inside a `toolResult` for these models
    (https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-terra.html). A document in the user
    prompt is still sent, as for any model that can't read a file the user chose, and Converse rejects it.

    The `gateway` arm is recorded through the Gateway's Bedrock route. The `bedrock` arm is capture-only: the project's
    AWS test account gets a 403 `AccessDeniedException` on every proprietary GPT model on Bedrock
    (https://github.com/pydantic/pydantic-ai/pull/14580), so its serialized request is captured at `before-send`, which
    answers it instead of sending it.
    """
    provider = (
        gateway_provider(
            'bedrock',
            api_key=gateway_api_key or 'test-api-key',
            base_url=os.getenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.info/proxy'),
        )
        if via_gateway
        else BedrockProvider(
            region_name='us-east-1',
            aws_access_key_id='AKIA6666666666666666',
            aws_secret_access_key='6666666666666666666666666666666666666666',
        )
    )
    model = BedrockConverseModel(
        'global.openai.gpt-5.6-sol' if via_gateway else 'us.openai.gpt-6.1-terra', provider=provider
    )
    agent = Agent(model)
    image = BinaryContent(
        data=b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82',
        media_type='image/png',
        identifier='chart',
    )
    document = BinaryContent(data=b'%PDF-1.4', media_type='application/pdf', identifier='report')

    @agent.tool_plain
    def get_files() -> list[BinaryContent]:
        return [image, document]

    usage = {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2}
    tool_use: dict[str, Any] = {'toolUse': {'toolUseId': 'tooluse_1', 'name': 'get_files', 'input': {}}}
    responses: Iterator[dict[str, Any]] = iter(
        [
            {
                'output': {'message': {'role': 'assistant', 'content': [tool_use]}},
                'stopReason': 'tool_use',
                'usage': usage,
            },
            {
                'output': {'message': {'role': 'assistant', 'content': [{'text': 'ok'}]}},
                'stopReason': 'end_turn',
                'usage': usage,
            },
            {
                'output': {'message': {'role': 'assistant', 'content': [{'text': 'ok'}]}},
                'stopReason': 'end_turn',
                'usage': usage,
            },
        ]
    )
    sent: list[dict[str, Any]] = []

    def respond(request: AWSPreparedRequest, **_: object) -> AWSResponse | None:
        assert isinstance(request.body, bytes)
        sent.append(json.loads(request.body))
        if via_gateway:
            return None
        body = io.BytesIO(json.dumps(next(responses)).encode())
        return AWSResponse(request.url, 200, HTTPHeaders(), HTTPResponse(body=body, preload_content=False))

    # botocore sends the response a `before-send` handler returns instead of the request, though the stubs type every
    # handler as returning `None`.
    model.client.meta.events.register_last('before-send.bedrock-runtime.Converse', respond)  # pyright: ignore[reportArgumentType]

    # The prompt document gets its own run: Converse rejects any request that carries it.
    await agent.run('Summarize the files.')

    assert sent[-1]['messages'] == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'Summarize the files.'}]},
            {
                'role': 'assistant',
                'content': [{'toolUse': {'toolUseId': IsStr(), 'name': 'get_files', 'input': {}}}],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'toolResult': {
                            'toolUseId': IsStr(),
                            'content': [
                                {'text': 'See file chart.'},
                                {
                                    'text': 'File report (application/pdf, 8 bytes) was not sent: this model cannot read documents.'
                                },
                            ],
                            'status': 'success',
                        }
                    },
                    {
                        'text': IsStr(
                            regex=r'<pyai:tool_result tool_name="get_files" tool_call_id=".+" file_id="chart">'
                        )
                    },
                    {
                        'image': {
                            'format': 'png',
                            'source': {
                                'bytes': 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC'
                            },
                        }
                    },
                    {'text': '</pyai:tool_result>'},
                ],
            },
        ]
    )

    with (
        pytest.raises(ModelHTTPError, match=r"status_code: 400.*This model doesn't support documents")
        if via_gateway
        else nullcontext()
    ):
        await agent.run(['Summarize this report.', document])

    assert sent[-1]['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'Summarize this report.'},
                    {'document': {'name': 'Document 1', 'format': 'pdf', 'source': {'bytes': 'JVBERi0xLjQ='}}},
                ],
            }
        ]
    )

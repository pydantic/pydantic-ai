"""Tests for how Bedrock Converse sends files to the OpenAI GPT models.

Their AWS model cards say Converse rejects `document` blocks and an `image` inside a `toolResult`.
"""

from __future__ import annotations as _annotations

import os

import pytest

from pydantic_ai import Agent, BinaryContent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.providers.gateway import gateway_provider

from ..._inline_snapshot import snapshot
from ...conftest import IsStr, try_import
from ..conftest import capture_bedrock_request_bodies

with try_import() as imports_successful:
    from pydantic_ai.models.bedrock import BedrockConverseModel

pytestmark = [pytest.mark.skipif(not imports_successful(), reason='bedrock not installed'), pytest.mark.vcr]


@pytest.mark.vcr(additional_matchers=['body'])
@pytest.mark.moves_cache_prefix(reason='the prompt-document run starts a new conversation')
async def test_bedrock_openai_converse_file_inputs(allow_model_requests: None, gateway_api_key: str | None):
    """GPT-5.6, GPT-6, GPT-6.1 and GPT-6.2 on Converse get a tool's image after the `toolResult`, and a tool's document as a note.

    Their AWS model cards say Converse rejects `document` blocks and an `image` inside a `toolResult` for these models
    (https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-terra.html). A document in the user
    prompt is still sent, as for any model that can't read a file the user chose, and Converse rejects it.

    Recorded through the Gateway's Bedrock route: the project's AWS test account gets a 403 `AccessDeniedException` on
    every proprietary GPT model on Bedrock (https://github.com/pydantic/pydantic-ai/pull/14580).
    """
    provider = gateway_provider(
        'bedrock',
        api_key=gateway_api_key or 'test-api-key',
        base_url=os.getenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.info/proxy'),
    )
    model = BedrockConverseModel('global.openai.gpt-5.6-sol', provider=provider)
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

    with capture_bedrock_request_bodies(model, 'Converse') as sent:
        # The prompt document gets its own run: Converse rejects any request that carries it.
        await agent.run('Summarize the files.')
        with pytest.raises(ModelHTTPError, match=r"status_code: 400.*This model doesn't support documents"):
            await agent.run(['Summarize this report.', document])

    assert sent[1]['messages'] == snapshot(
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

    assert sent[2]['messages'] == snapshot(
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

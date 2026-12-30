import json
import re

import pytest

from pydantic_ai import Agent, BinaryContent
from pydantic_ai.exceptions import UserError

from ..conftest import TestEnv, try_import

with try_import() as imports_successful:
    import httpx2
    import openai

    from pydantic_ai.embeddings import infer_embedding_model
    from pydantic_ai.embeddings.openai import OpenAIEmbeddingModel
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.sarvam import SarvamProvider


pytestmark = pytest.mark.skipif(not imports_successful(), reason='openai not installed')


def test_sarvam_provider():
    provider = SarvamProvider(api_key='api-key')
    assert provider.name == 'sarvam'
    assert provider.base_url == 'https://api.sarvam.ai/v2'
    assert isinstance(provider.client, openai.AsyncOpenAI)
    assert provider.client.api_key == 'api-key'


def test_sarvam_provider_api_key_from_env(env: TestEnv):
    env.set('SARVAM_API_KEY', 'env-api-key')
    assert SarvamProvider().client.api_key == 'env-api-key'


def test_sarvam_embedding_model_by_name(env: TestEnv):
    env.set('SARVAM_API_KEY', 'env-api-key')
    model = infer_embedding_model('sarvam:embeddinggemma-2')
    assert isinstance(model, OpenAIEmbeddingModel)
    assert model.model_name == 'embeddinggemma-2'
    assert model.system == 'sarvam'
    assert model.base_url == 'https://api.sarvam.ai/v2/'


def test_sarvam_provider_need_api_key(env: TestEnv):
    env.remove('SARVAM_API_KEY')
    with pytest.raises(
        UserError,
        match=re.escape(
            'Set the `SARVAM_API_KEY` environment variable or pass it via `SarvamProvider(api_key=...)` '
            'to use the Sarvam provider.'
        ),
    ):
        SarvamProvider()


def test_sarvam_provider_openai_client():
    """The provider reports the endpoint of the client it was given, not Sarvam's default."""
    client = openai.AsyncOpenAI(api_key='api-key', base_url='https://sarvam.example/v2')
    provider = SarvamProvider(openai_client=client)
    assert provider.client is client
    assert provider.base_url == 'https://sarvam.example/v2/'


@pytest.mark.parametrize('model_name', ['sarvam-105b', 'sarvam-105b-conversations'])
async def test_sarvam_file_input_gates(allow_model_requests: None, model_name: str):
    """PDFs, audio and images (on text-only models) are replaced with notes, while plain-text documents still inline.

    Not a VCR test: this pins client-side file gating (`openai_chat_supports_document_input=False`,
    `supports_audio_file_input=False`, `supports_image_input=False`) on the outgoing payload before it hits the API.
    """
    requests: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            message = {
                'role': 'assistant',
                'content': None,
                'tool_calls': [
                    {
                        'id': 'call_1',
                        'type': 'function',
                        'function': {'name': 'get_files', 'arguments': '{}'},
                    }
                ],
            }
            finish_reason = 'tool_calls'
        else:
            message = {'role': 'assistant', 'content': 'DONE'}
            finish_reason = 'stop'
        return httpx2.Response(
            200,
            json={
                'id': f'chatcmpl-{len(requests)}',
                'object': 'chat.completion',
                'created': 0,
                'model': model_name,
                'choices': [{'index': 0, 'message': message, 'finish_reason': finish_reason}],
            },
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        provider = SarvamProvider(api_key='api-key', http_client=http_client)
        model = OpenAIChatModel(model_name, provider=provider)
        agent = Agent(model)

        @agent.tool_plain
        def get_files() -> list[BinaryContent]:
            """Return PDF, audio, image and plain-text files."""
            return [
                BinaryContent(b'%PDF-1.4', media_type='application/pdf'),
                BinaryContent(b'RIFF', media_type='audio/wav'),
                BinaryContent(b'\xff\xd8\xff', media_type='image/jpeg'),
                BinaryContent(b'plain-text-body', media_type='text/plain'),
            ]

        result = await agent.run('Fetch the files.')
        assert result.output == 'DONE'

        second_body = json.dumps(requests[1])
        assert '"type": "file"' not in second_body
        assert 'input_audio' not in second_body
        assert 'image_url' not in second_body
        assert 'plain-text-body' in second_body

        with pytest.raises(
            UserError,
            match=re.escape("The 'sarvam' provider does not support document input via the Chat Completions API."),
        ):
            await agent.run(['Read this PDF.', BinaryContent(b'%PDF-1.4', media_type='application/pdf')])

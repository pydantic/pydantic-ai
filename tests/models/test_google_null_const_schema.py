"""Record that a hand-written null `const` reaches Gemini as the `null` type."""

import pytest

from pydantic_ai import Agent, Tool

from .._inline_snapshot import snapshot
from ..conftest import RequestCapture, try_import

with try_import() as imports_successful:
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='google-genai not installed'),
    pytest.mark.vcr,
]


async def test_google_null_const_reaches_the_wire(
    allow_model_requests: None, gemini_api_key: str, request_capture: RequestCapture
):
    """A hand-written `{"const": null}` goes out as the `null` type, which Gemini holds the model to."""
    provider = GoogleProvider(api_key=gemini_api_key, http_client=request_capture.http_client(timeout=30))
    model = GoogleModel('gemini-3.5-flash-lite', provider=provider)
    received: list[dict[str, object]] = []

    def archive(**kwargs: object) -> str:
        received.append(kwargs)
        return 'archived'

    tool = Tool.from_schema(
        archive,
        name='archive',
        description='Archive the ticket.',
        json_schema={'type': 'object', 'properties': {'deleted_at': {'const': None}}, 'required': ['deleted_at']},
    )

    await Agent(model, tools=[tool]).run('Call `archive` once with `deleted_at` set to the string "yesterday".')

    assert received == snapshot([{'deleted_at': None}])
    assert request_capture.body(':generateContent', index=0)['tools'] == snapshot(
        [
            {
                'functionDeclarations': [
                    {
                        'description': 'Archive the ticket.',
                        'name': 'archive',
                        'parameters_json_schema': {
                            'type': 'object',
                            'properties': {'deleted_at': {'type': 'null'}},
                            'required': ['deleted_at'],
                        },
                    }
                ]
            }
        ]
    )

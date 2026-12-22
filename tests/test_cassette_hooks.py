"""The recording hooks only run while a cassette is being recorded, so replay never reaches them."""

from __future__ import annotations

import gzip
import json
from typing import cast

import brotli
import pytest
from cassetter import RawRequest, RawResponse, SkipRecording

from ._inline_snapshot import snapshot
from .cassette_hooks import (
    before_record_request,
    before_record_response,
    filter_headers,
    normalize_uri,
    scrub_vertex_project,
    scrub_vertex_project_in_text,
    scrub_xml_credentials,
)


def _request(uri: str = 'https://api.example.com/v1', body: bytes | None = None, **headers: str) -> RawRequest:
    return RawRequest(method='POST', uri=uri, headers={k: [v] for k, v in headers.items()}, body=body)


def _response(body: bytes | None = None, **headers: str) -> RawResponse:
    return RawResponse(status=200, headers={k: [v] for k, v in headers.items()}, body=body)


def test_filtered_headers_removed_and_lowercased():
    headers = filter_headers(
        {
            'Content-Type': ['application/json'],
            'Authorization': ['some-token'],
            'Date': ['some-date-string'],
            'X-Test': ['some-token'],
            'cf-ray': ['abc'],
            'anthropic-ratelimit-requests-remaining': ['5'],
            'Other-Header': ['test-value'],
            'x-xet-hash': ['keep'],
            'X-Amzn-Bedrock-Input-Token-Count': ['keep'],
            'x-goog-upload-url': ['keep'],
        }
    )
    assert headers == snapshot(
        {
            'content-type': ['application/json'],
            'other-header': ['test-value'],
            'x-xet-hash': ['keep'],
            'x-amzn-bedrock-input-token-count': ['keep'],
            'x-goog-upload-url': ['keep'],
        }
    )


@pytest.mark.parametrize('url', ['https://oauth2.googleapis.com/token', 'https://auth.openai.com/oauth/token'])
def test_oauth_token_exchanges_are_not_recorded(url: str):
    with pytest.raises(SkipRecording):
        before_record_request(_request(url))


def test_oauth_credentials_are_scrubbed():
    request = before_record_request(
        _request(
            body=b'code=oauth-code&code_verifier=oauth-verifier&refresh_token=oauth-refresh',
            **{
                'Content-Type': 'application/x-www-form-urlencoded',
                'Authorization': 'Bearer oauth-access',
                'ChatGPT-Account-ID': 'oauth-account',
            },
        )
    )
    response = before_record_response(
        _response(
            body=b'{"access_token":"oauth-access","refresh_token":"oauth-refresh","id_token":"oauth-id"}',
            **{'Content-Type': 'application/json'},
        )
    )
    assert b'oauth-' not in (request.body or b'') + (response.body or b'')
    assert (request.headers, request.body) == snapshot(
        (
            {'content-type': ['application/x-www-form-urlencoded']},
            b'code=scrubbed&code_verifier=scrubbed&refresh_token=scrubbed',
        )
    )
    assert (response.headers, response.body) == snapshot(
        (
            {'content-type': ['application/json']},
            b'{"access_token": "scrubbed", "refresh_token": "scrubbed", "id_token": "scrubbed"}',
        )
    )


def test_elevenlabs_credentials_and_owner_identity_are_scrubbed():
    request = before_record_request(
        _request(body=None, **{'xi-api-key': 'elevenlabs-key', 'Content-Type': 'application/json'})
    )
    signed_url = before_record_response(
        _response(
            body=b'{"signed_url":"wss://api.elevenlabs.io/v1/convai/conversation?agent_id=agent_1&conversation_signature=secret"}',
            **{'Content-Type': 'application/json'},
        )
    )
    agent = before_record_response(
        _response(
            body=json.dumps(
                {
                    'agent_id': 'agent_1',
                    'access_info': {'creator_name': 'Jane Doe', 'creator_email': 'jane@example.com', 'role': 'admin'},
                    'collaborators': [{'creator_name': 'John Doe'}, 'viewer'],
                }
            ).encode(),
            **{'Content-Type': 'application/json'},
        )
    )
    assert (request.headers, json.loads(signed_url.body or b''), json.loads(agent.body or b'')) == snapshot(
        (
            {'content-type': ['application/json']},
            {
                'signed_url': 'wss://api.elevenlabs.io/v1/convai/conversation?agent_id=agent_1&conversation_signature=scrubbed'
            },
            {
                'agent_id': 'agent_1',
                'access_info': {'creator_name': 'scrubbed', 'creator_email': 'scrubbed', 'role': 'admin'},
                'collaborators': [{'creator_name': 'scrubbed'}, 'viewer'],
            },
        )
    )


def test_fishaudio_livekit_join_token_and_workspace_id_are_scrubbed():
    session = before_record_response(
        _response(
            body=json.dumps(
                {
                    'session_id': 'sess_1',
                    'transport': 'livekit',
                    'livekit_url': 'wss://livekit.fish.audio',
                    'token': 'eyJhbGciOiJIUzI1NiJ9.secret',
                }
            ).encode(),
            **{'Content-Type': 'application/json'},
        )
    )
    assert json.loads(session.body or b'') == {
        'session_id': 'sess_1',
        'transport': 'livekit',
        'livekit_url': 'wss://livekit.example',
        'token': 'scrubbed',
    }
    listing = before_record_response(
        _response(
            body=json.dumps(
                {
                    'agent_id': 'agent_1',
                    'workspace_id': 'ws_secret_top',
                    'tools': [{'tool_id': 't1', 'workspace_id': 'ws_secret_nested'}],
                }
            ).encode(),
            **{'Content-Type': 'application/json'},
        )
    )
    assert json.loads(listing.body or b'') == {
        'agent_id': 'agent_1',
        'workspace_id': 'scrubbed',
        'tools': [{'tool_id': 't1', 'workspace_id': 'scrubbed'}],
    }


@pytest.mark.parametrize('content_type', ['application/json', 'text/event-stream', None])
def test_safety_identifier_is_scrubbed(content_type: str | None):
    body = '{"safety_identifier":"synthetic-user-id","output":[]}'
    if content_type != 'application/json':
        body = f'data: {{"response":{body}}}\n\ndata: [DONE]\n\n'
    headers = {'content-type': content_type} if content_type is not None else {}
    response = before_record_response(_response(body=body.encode(), **headers))
    assert response.body is not None
    assert b'synthetic-user-id' not in response.body
    assert b'scrubbed' in response.body


def test_account_id_is_scrubbed_from_responses_only():
    """OpenRouter error responses echo the recording account's id; a request's `user_id` is the caller's own."""
    json_headers = {'content-type': 'application/json'}
    response = before_record_response(
        _response(body=b'{"error":{"code":400},"user_id":"user_synthetic"}', **json_headers)
    )
    assert response.body is not None
    assert json.loads(response.body) == {'error': {'code': 400}, 'user_id': 'scrubbed'}
    request = before_record_request(_request(body=b'{"user_id":"pydantic-ai-test-user"}', **json_headers))
    assert request.body is not None
    assert json.loads(request.body) == {'user_id': 'pydantic-ai-test-user'}


def test_system_fingerprint_is_scrubbed_from_responses_only():
    """`system_fingerprint` identifies the serving backend build, so responses blank it in JSON and event
    streams while requests keep it."""
    json_headers = {'content-type': 'application/json'}
    fingerprint_response = before_record_response(
        _response(body=b'{"system_fingerprint":"fp_synthetic"}', **json_headers)
    )
    assert fingerprint_response.body is not None
    assert json.loads(fingerprint_response.body) == {'system_fingerprint': 'scrubbed'}
    fingerprint_request = before_record_request(_request(body=b'{"system_fingerprint":"fp_synthetic"}', **json_headers))
    assert fingerprint_request.body is not None
    assert json.loads(fingerprint_request.body) == {'system_fingerprint': 'fp_synthetic'}
    fingerprint_stream = before_record_response(
        _response(
            body=b'data: {"system_fingerprint":"fp_synthetic","choices":[]}\n\ndata: ["fp_synthetic"]\n\ndata: [DONE]\n\n',
            **{'content-type': 'text/event-stream'},
        )
    )
    assert fingerprint_stream.body is not None
    assert b'"system_fingerprint": "scrubbed"' in fingerprint_stream.body
    assert b'data: ["fp_synthetic"]' in fingerprint_stream.body
    assert fingerprint_stream.body.endswith(b'data: [DONE]\n\n')


@pytest.mark.parametrize(
    'body, content_type, expected',
    [
        pytest.param(
            b'{"id":"resp_1","access_programs":{"program":"synthetic"}}',
            'application/json',
            b'{"id": "resp_1", "access_programs": null}',
            id='json',
        ),
        pytest.param(
            b'event: response.created\ndata: {"response":{"id":"resp_1","access_programs":{"program":"synthetic"}}}\n\n',
            'text/event-stream',
            b'event: response.created\ndata: {"response": {"id": "resp_1", "access_programs": null}}\n\n',
            id='stream',
        ),
        pytest.param(
            b'{"id":"resp_1","access_programs":null,"metadata":{"access_programs":"mine"}}',
            'application/json',
            b'{"id": "resp_1", "access_programs": null, "metadata": {"access_programs": "mine"}}',
            id='caller-metadata-kept',
        ),
        pytest.param(
            b': keep-alive\n\ndata: {"response":{"access_programs":{"program":"synthetic"}}}\n\ndata: {"type":"done"}\n\n',
            'text/event-stream',
            b': keep-alive\n\ndata: {"response": {"access_programs": null}}\n\ndata: {"type":"done"}\n\n',
            id='stream-with-comment',
        ),
        pytest.param(b'not json "access_programs"', 'text/plain', b'not json "access_programs"', id='not-json'),
        pytest.param(
            b'data: {"access_programs": cut off\n\n',
            'text/event-stream',
            b'data: {"access_programs": cut off\n\n',
            id='stream-event-not-json',
        ),
    ],
)
def test_access_programs_are_cleared_from_responses(body: bytes, content_type: str, expected: bytes):
    """The recorder sets the recording account's `access_programs` in OpenAI Responses bodies to null."""
    response = before_record_response(_response(body=body, **{'content-type': content_type}))
    assert response.body == expected


@pytest.mark.parametrize('encoding', ['gzip', 'br'])
def test_compressed_bodies_are_inflated_before_scrubbing(encoding: str):
    raw = b'{"access_token": "secret", "ok": true}'
    compressed = gzip.compress(raw) if encoding == 'gzip' else cast('bytes', brotli.compress(raw))  # pyright: ignore[reportUnknownMemberType]
    response = before_record_response(
        _response(body=compressed, **{'content-type': 'application/json', 'content-encoding': encoding})
    )
    assert 'content-encoding' not in response.headers
    assert response.body is not None
    assert json.loads(response.body) == {'access_token': 'scrubbed', 'ok': True}


def test_undecodable_body_keeps_its_content_encoding():
    response = before_record_response(
        _response(body=b'\x1f\x8bnot really gzip', **{'content-type': 'application/json', 'content-encoding': 'gzip'})
    )
    assert response.headers['content-encoding'] == ['gzip']
    assert response.body == b'\x1f\x8bnot really gzip'


def test_smart_characters_are_normalized():
    response = before_record_response(
        # Escaped so the `fix-smartquotes` pre-commit hook leaves the fixture alone.
        _response(
            body='{"text": "\u201cquoted\u201d \u2014 it\u2019s\u2026"}'.encode(),
            **{'content-type': 'application/json'},
        )
    )
    assert response.body == snapshot(b'{"text": "\\"quoted\\" -- it\'s..."}')


def test_json_array_body_is_normalized_without_scrubbing():
    response = before_record_response(
        _response(body='[{"access_token": "kept"}, "\u2019"]'.encode(), **{'content-type': 'application/json'})
    )
    assert response.body == b'[{"access_token": "kept"}, "\'"]'


def test_non_json_body_under_json_content_type_is_kept():
    response = before_record_response(_response(body=b'\x00\x01 not json', **{'content-type': 'application/json'}))
    assert response.body == b'\x00\x01 not json'


def test_empty_bodies_pass_through():
    assert before_record_request(_request(body=None)).body is None
    assert before_record_response(_response(body=b'')).body == b''
    assert before_record_response(_response(body=b'plain', **{'content-type': 'text/plain'})).body == b'plain'


def test_aws_account_id_is_scrubbed_from_request_uri():
    request = before_record_request(
        _request(
            'https://bedrock-runtime.us-east-1.amazonaws.com/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A111122223333%3Ainference-profile%2Fus.anthropic.claude/converse'
        )
    )
    assert request.uri == snapshot(
        'https://bedrock-runtime.us-east-1.amazonaws.com/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Ainference-profile%2Fus.anthropic.claude/converse'
    )


@pytest.mark.parametrize(
    'host',
    [
        'aiplatform.googleapis.com',
        'europe-west4-aiplatform.googleapis.com',
        'aiplatform.us.rep.googleapis.com',
        'storage.googleapis.com',
    ],
)
def test_vertex_project_is_scrubbed_from_request_uri(host: str):
    """Unit test, like the ones below: recording hooks don't run on replay, so no VCR test reaches them."""
    uri = f'https://{host}/v1beta1/projects/my-project-123/locations/global'
    assert before_record_request(_request(uri)).uri == f'https://{host}/v1beta1/projects/pydantic-ai/locations/global'


def test_scrub_vertex_project_uri_forms():
    """Project numbers and query parameters are covered; wildcards and other hosts' `/projects/` are kept."""
    assert scrub_vertex_project('https://storage.googleapis.com/storage/v1/b?project=my-project-123') == snapshot(
        'https://storage.googleapis.com/storage/v1/b?project=pydantic-ai'
    )
    assert scrub_vertex_project('https://aiplatform.googleapis.com/v1/projects/111122223333') == snapshot(
        'https://aiplatform.googleapis.com/v1/projects/123456789012'
    )
    assert scrub_vertex_project(
        'https://storage.googleapis.com/b/o?userProject=my-project-123&%24userProject=my-project-123'
    ) == snapshot('https://storage.googleapis.com/b/o?userProject=pydantic-ai&%24userProject=pydantic-ai')
    for uri in (
        'https://storage.googleapis.com/storage/v1/projects/_/buckets/b',
        'https://api.example.com/v1/projects/my-project-123/items',
    ):
        assert scrub_vertex_project(uri) == uri
    # A replay under another billing project matches its recording.
    uri = 'https://storage.googleapis.com/b/o?userProject='
    assert normalize_uri(f'{uri}my-project-123') == normalize_uri(f'{uri}pydantic-ai')


def test_scrub_vertex_project_in_text(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('GOOGLE_PROJECT', raising=False)
    monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'my-env-project')
    text = """\
projects/my-project-123/locations/global/models/m
//aiplatform.googleapis.com/projects/my-project-123
projects%2Fmy-project-123%2Flocations%2Fglobal
projects%2fmy-project-123%2flocations%2fglobal
consumer: projects/111122223333, project_number:111122223333, "projectNumber": "111122223333"
project 111122223333: https://console.developers.google.com/apis?project=my-project-123
projects/111122223333/locations/global
gen-lang-client-0000000000
service-111122223333@gcp-sa-aiplatform.iam.gserviceaccount.com 111122223333-compute@developer.gserviceaccount.com
runner@my-project-123.iam.gserviceaccount.com
Permission denied on resource project my-env-project.
"projectId": "my-env-project"
kept: gs://my-env-project/file.png {"bucket": "my-env-project"} /projects/my-project-123/items
"""
    assert scrub_vertex_project_in_text(text) == snapshot("""\
projects/pydantic-ai/locations/global/models/m
//aiplatform.googleapis.com/projects/pydantic-ai
projects%2Fpydantic-ai%2Flocations%2Fglobal
projects%2fpydantic-ai%2flocations%2fglobal
consumer: projects/123456789012, project_number:123456789012, "projectNumber": "123456789012"
project 123456789012: https://console.developers.google.com/apis?project=pydantic-ai
projects/123456789012/locations/global
pydantic-ai
service-123456789012@gcp-sa-aiplatform.iam.gserviceaccount.com 123456789012-compute@developer.gserviceaccount.com
runner@pydantic-ai.iam.gserviceaccount.com
Permission denied on resource project pydantic-ai.
"projectId": "pydantic-ai"
kept: gs://my-env-project/file.png {"bucket": "my-env-project"} /projects/my-project-123/items
""")


def test_vertex_project_is_scrubbed_from_bodies_and_headers():
    body = b'{"name": "projects/my-project-123/locations/global"}'
    headers = {'content-type': 'application/json', 'location': 'projects/my-project-123/locations/global'}
    request = before_record_request(_request(body=body, **headers))
    response = before_record_response(_response(body=body, **headers))
    for recorded in (request, response):
        assert recorded.body == b'{"name": "projects/pydantic-ai/locations/global"}'
        assert recorded.headers['location'] == ['projects/pydantic-ai/locations/global']
    assert before_record_response(_response(body=b'\xff\x00')).body == b'\xff\x00'


def test_normalize_uri_erases_region_project_and_account():
    assert normalize_uri(
        'https://bedrock-runtime.eu-west-2.amazonaws.com/model/arn:aws:bedrock:eu-west-2:111122223333:inference-profile/x/converse'
    ) == snapshot(
        'https://bedrock-runtime.REGION.amazonaws.com/model/arn:aws:bedrock:eu-west-2:123456789012:inference-profile/x/converse'
    )
    assert normalize_uri(
        'https://us-central1-aiplatform.googleapis.com/v1/projects/my-project/locations/us-central1/publishers/google/models/gemini:generateContent'
    ) == snapshot(
        'https://aiplatform.googleapis.com/v1/projects/PROJECT/locations/REGION/publishers/google/models/gemini:generateContent'
    )
    assert normalize_uri('https://api.openai.com/v1/responses') == 'https://api.openai.com/v1/responses'
    uri = 'https://api.cloudflare.com/client/v4/accounts/private-account/ai/v1/chat/completions'
    expected = 'https://api.cloudflare.com/client/v4/accounts/ACCOUNT/ai/v1/chat/completions'
    assert normalize_uri(uri) == expected
    assert before_record_request(_request(uri)).uri == expected


def test_normalize_uri_drops_anthropic_beta_query():
    assert normalize_uri('https://api.anthropic.com/v1/messages?beta=true') == 'https://api.anthropic.com/v1/messages'
    assert normalize_uri('https://api.anthropic.com/v1/files?beta=true&limit=20') == (
        'https://api.anthropic.com/v1/files?limit=20'
    )
    assert normalize_uri('https://api.anthropic.com/v1/files?limit=20') == 'https://api.anthropic.com/v1/files?limit=20'


def test_scrub_xml_credentials_redacts_sts_tokens():
    xml_body = (
        b'<AssumeRoleWithWebIdentityResponse>'
        b'<Credentials>'
        b'<AccessKeyId>ASIA1234</AccessKeyId>'
        b'<SecretAccessKey>secret123</SecretAccessKey>'
        b'<SessionToken>token456</SessionToken>'
        b'<Expiration>2026-01-01T00:00:00Z</Expiration>'
        b'</Credentials>'
        b'</AssumeRoleWithWebIdentityResponse>'
    )
    assert scrub_xml_credentials(xml_body) == snapshot(
        b'<AssumeRoleWithWebIdentityResponse><Credentials><AccessKeyId>SCRUBBED</AccessKeyId><SecretAccessKey>SCRUBBED</SecretAccessKey><SessionToken>SCRUBBED</SessionToken><Expiration>2099-01-01T00:00:00Z</Expiration></Credentials></AssumeRoleWithWebIdentityResponse>'
    )


def test_scrub_xml_credentials_only_touches_credentials():
    assert scrub_xml_credentials(b'<Response>ok</Response>') == b'<Response>ok</Response>'
    # Dispatch is on the content type, so JSON carrying a `<Credentials>` tag is left to the JSON scrubber.
    response = before_record_response(
        _response(body=b'{"xml": "<Credentials>secret</Credentials>"}', **{'content-type': 'application/json'})
    )
    assert response.body == b'{"xml": "<Credentials>secret</Credentials>"}'
    response = before_record_response(
        _response(body=b'<Credentials>secret</Credentials>', **{'content-type': 'text/xml'})
    )
    assert response.body == snapshot(b'<Credentials>secret</Credentials>')

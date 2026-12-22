"""What cassetter records, and how a request is matched, across the whole suite.

`before_record_request` / `before_record_response` run on live traffic before it is written to a cassette:
they drop noisy headers, scrub credentials the built-in filters don't know about, anonymize account and
project identifiers, and normalize the smart quotes LLM APIs return so cassettes and the snapshots built
from them stay ASCII. `normalize_uri` runs on
both recorded and incoming URIs at match time, so a cassette recorded against one AWS account, GCP
project or Anthropic SDK version replays for another.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import unicodedata
import urllib.parse
import zlib
from typing import Any, cast

import brotli
from cassetter import RawRequest, RawResponse, SkipRecording

from pydantic_ai._utils import is_str_dict

# Smart quote and special character normalization.
# LLM APIs sometimes return smart quotes and special Unicode characters in responses.
# These are captured in cassettes, which then populate snapshots
# which in turn cause linter complaints about non-ASCII characters.
# Fixing these manually in the snapshots doesn't help,
# because the snapshots are asserted on test reruns against the cassettes.
# Normalizing to ASCII equivalents ensures consistent, portable cassette files and stable snapshots.
SMART_CHAR_MAP = {
    '\u2018': "'",  # LEFT SINGLE QUOTATION MARK
    '\u2019': "'",  # RIGHT SINGLE QUOTATION MARK
    '\u201c': '"',  # LEFT DOUBLE QUOTATION MARK
    '\u201d': '"',  # RIGHT DOUBLE QUOTATION MARK
    '\u2013': '-',  # EN DASH
    '\u2014': '--',  # EM DASH
    '\u2026': '...',  # HORIZONTAL ELLIPSIS
}
SMART_CHAR_TRANS = str.maketrans(SMART_CHAR_MAP)


def normalize_smart_chars(text: str) -> str:
    """Normalize smart quotes and special characters to ASCII equivalents."""
    # First use the translation table for known characters
    text = text.translate(SMART_CHAR_TRANS)
    # Then apply NFKC normalization for any remaining special chars
    return unicodedata.normalize('NFKC', text)


def normalize_body(obj: Any) -> Any:
    """Recursively normalize smart characters in all strings within a data structure."""
    if isinstance(obj, str):
        return normalize_smart_chars(obj)
    elif isinstance(obj, dict):
        return {k: normalize_body(v) for k, v in cast('dict[Any, Any]', obj).items()}
    elif isinstance(obj, list):
        return [normalize_body(item) for item in cast('list[Any]', obj)]
    return obj


FILTERED_HEADER_PREFIXES = ['anthropic-', 'cf-', 'x-']
FILTERED_HEADERS = {
    'authorization',
    'chatgpt-account-id',
    'cookie',
    'date',
    'openai-organization',
    'openai-project',
    'request-id',
    'server',
    'user-agent',
    'via',
    'set-cookie',
    'api-key',
    'dg-project-id',
    'xi-api-key',
}
ALLOWED_HEADER_PREFIXES = {
    # required by huggingface_hub.file_download used by test_embeddings.py::TestSentenceTransformers
    'x-xet-',
    # required for Bedrock embeddings to preserve token count headers
    'x-amzn-bedrock-',
}
ALLOWED_HEADERS = {
    # required by huggingface_hub.file_download used by test_embeddings.py::TestSentenceTransformers
    'x-repo-commit',
    'x-linked-size',
    'x-linked-etag',
    # required for test_google_model_file_search_tool
    'x-goog-upload-url',
    'x-goog-upload-status',
    # recorded as `gen_ai.response.id` on TypeSafe's `decide` spans
    'x-typesafe-request-id',
}

SCRUBBED_JSON_FIELDS = ('access_token', 'id_token', 'refresh_token', 'safety_identifier')
# OpenRouter error responses echo the id of the account whose key made the request. Requests keep `user_id`: Z.AI
# takes the caller's own end-user id there.
# `system_fingerprint` identifies the serving backend build behind a routed provider, so responses blank it too.
SCRUBBED_RESPONSE_JSON_FIELDS = ('user_id', 'system_fingerprint')
# ElevenLabs `GET /v1/convai/agents/{id}` carries the workspace owner's identity in `access_info`, and Fish Audio
# agent/tool responses carry the recording account's `workspace_id` at top level and inside `tools[]`.
SCRUBBED_NESTED_JSON_FIELDS = ('creator_email', 'creator_name', 'workspace_id')
SCRUBBED_FORM_FIELDS = (
    'assertion',
    'client_id',
    'client_secret',
    'code',
    'code_verifier',
    'refresh_token',
    'RoleArn',
    'RoleSessionName',
)

# Token exchanges carry credentials in both directions and are never what a test is about.
SKIPPED_ENDPOINTS = {
    ('oauth2.googleapis.com', '/token'),
    ('auth.openai.com', '/oauth/token'),
}

_AWS_ACCOUNT_ID_IN_ARN = re.compile(r'(arn(?:%3A|:)aws(?:%3A|:)bedrock(?:%3A|:)[^:%]*(?:%3A|:))\d{12}((?:%3A|:))')
_SCRUBBED_AWS_ACCOUNT_ID = r'\g<1>123456789012\2'
_CLOUDFLARE_ACCOUNT_ID_IN_PATH = re.compile(r'/accounts/[^/]+/')
_BEDROCK_HOST = re.compile(r'bedrock-runtime\.[a-z0-9-]+\.amazonaws\.com')
_VERTEX_HOST = re.compile(r'[a-z0-9-]+-aiplatform\.googleapis\.com')
_VERTEX_LOCATION = re.compile(r'/locations/[a-z0-9-]+/')
_VERTEX_PROJECT = re.compile(r'/projects/[a-z0-9-]+/')
# A Google Cloud URI names the project in its path, or in a `project` or billing `userProject` query parameter. Cloud Storage writes `_` for
# "any project", which the character class leaves alone.
_GOOGLE_PROJECT_IN_URI = re.compile(
    r'(/projects(?:/|%2[Ff])|[?&](?:project|(?:\$|%24)?userProject)=)(?!123456789012)[a-z0-9-]+'
)
# Project numbers, as resource names, error messages and storage metadata spell them.
_GOOGLE_PROJECT_NUMBER = re.compile(
    r"""((?<![a-zA-Z])(?:projects(?:/|%2[Ff])|[Pp]roject(?:_number|Number)?["']?\s*[ :=#]\s*["']?))\d{9,}"""
)
# Service account addresses carry the project number, or the project id as their domain. `gcp-sa-*` domains are Google's.
_GOOGLE_SERVICE_ACCOUNT_NUMBER = re.compile(
    r'(?<=service-)\d{9,}(?=@[a-z0-9.-]*gserviceaccount\.com)|(?<!\d)\d{9,}(?=-compute@developer\.gserviceaccount\.com)'
)
_GOOGLE_SERVICE_ACCOUNT_PROJECT = re.compile(r'(?<=@)(?!gcp-sa-)[a-z0-9-]+(?=\.iam\.gserviceaccount\.com)')
# Response hooks aren't told the host, so these only match shapes that are Google's own.
_GOOGLE_PROJECT_IN_TEXT = re.compile(
    r"""(googleapis\.com/projects/|\.google\.com/[^\s"']*[?&]project="""
    r'|projects(?:/|%2[Ff])(?=[a-z0-9-]+(?:/|%2[Ff])(?:locations|global|buckets|topics|subscriptions|secrets|serviceAccounts)\b))'
    r'(?!123456789012)[a-z0-9-]+'
)
# The shape of the project ids Google AI Studio generates, recognizable wherever it appears.
_AI_STUDIO_PROJECT = re.compile(r'gen-lang-client-\d+')
# Anthropic SDKs before 2.3.0 hardcode `?beta=true` into beta endpoint paths; 2.3.0 stopped sending it,
# since the `anthropic-beta` header alone selects the beta API.
_ANTHROPIC_BETA_QUERY = re.compile(r'\?beta=true(&|$)')
_SAFETY_IDENTIFIER = re.compile(r'("safety_identifier"\s*:\s*)"(?:\\.|[^"\\])*"')
# ElevenLabs `GET /v1/convai/conversation/get-signed-url` bodies carry a short-lived conversation
# token in the query string of `signed_url`.
_SIGNED_URL_TOKEN = re.compile(r'(conversation_signature|token)=[^&]+')


def scrub_aws_account_id(uri: str) -> str:
    return _AWS_ACCOUNT_ID_IN_ARN.sub(_SCRUBBED_AWS_ACCOUNT_ID, uri)


def scrub_cloudflare_account_id(uri: str) -> str:
    parsed = urllib.parse.urlparse(uri)
    if parsed.hostname == 'api.cloudflare.com':
        return _CLOUDFLARE_ACCOUNT_ID_IN_PATH.sub('/accounts/ACCOUNT/', uri)
    return uri


def scrub_vertex_project(uri: str) -> str:
    """Record a Google Cloud request under the `pydantic-ai` project, the `vertex_provider` fixture's default."""
    if (urllib.parse.urlparse(uri).hostname or '').endswith('.googleapis.com'):
        uri = _GOOGLE_PROJECT_NUMBER.sub(r'\g<1>123456789012', uri)
        return _GOOGLE_PROJECT_IN_URI.sub(r'\1pydantic-ai', uri)
    return uri


def scrub_vertex_project_in_text(text: str) -> str:
    """Anonymize the Google Cloud project ids and numbers that a recorded body, header or frame names.

    An id written in prose has no shape to match on, so the one the recording environment is configured with is
    also replaced where the word `project` labels it. A bucket of the same name keeps its name.
    """
    text = _GOOGLE_PROJECT_NUMBER.sub(r'\g<1>123456789012', text)
    text = _GOOGLE_PROJECT_IN_TEXT.sub(r'\1pydantic-ai', text)
    text = _AI_STUDIO_PROJECT.sub('pydantic-ai', text)
    text = _GOOGLE_SERVICE_ACCOUNT_NUMBER.sub('123456789012', text)
    text = _GOOGLE_SERVICE_ACCOUNT_PROJECT.sub('pydantic-ai', text)
    for variable in ('GOOGLE_PROJECT', 'GOOGLE_CLOUD_PROJECT'):
        if project := os.getenv(variable):
            label = r"""((?<![a-zA-Z])[Pp]roject(?:_?[Ii][Dd])?["']?\s*[ :=]\s*["']?)"""
            text = re.sub(rf'{label}{re.escape(project)}(?![\w-])', r'\1pydantic-ai', text)
    return text


def _scrub_vertex_project_in_headers(headers: dict[str, list[str]]) -> dict[str, list[str]]:
    return {name: [scrub_vertex_project_in_text(value) for value in values] for name, values in headers.items()}


def _scrub_vertex_project_in_body(body: bytes | None) -> bytes | None:
    if not body:
        return body
    # `surrogateescape` round-trips the bytes of a binary body.
    text = body.decode('utf-8', 'surrogateescape')
    return scrub_vertex_project_in_text(text).encode('utf-8', 'surrogateescape')


def normalize_uri(uri: str) -> str:
    """Erase the region, project, account and SDK version a cassette was recorded with before matching.

    Bedrock cassettes are recorded in whatever region the recording developer's credentials use, and
    Vertex AI cassettes against their GCP project; neither is what the test asserts on. Anthropic
    cassettes recorded on an SDK that sends the `beta=true` query replay for one that doesn't.
    """
    uri = scrub_aws_account_id(uri)
    uri = scrub_cloudflare_account_id(uri)
    uri = scrub_vertex_project(uri)
    uri = _BEDROCK_HOST.sub('bedrock-runtime.REGION.amazonaws.com', uri)
    uri = _VERTEX_HOST.sub('aiplatform.googleapis.com', uri)
    uri = _VERTEX_LOCATION.sub('/locations/REGION/', uri)
    uri = _VERTEX_PROJECT.sub('/projects/PROJECT/', uri)
    return _ANTHROPIC_BETA_QUERY.sub(lambda m: '?' if m[1] else '', uri)


def filter_headers(headers: dict[str, list[str]]) -> dict[str, list[str]]:
    """Drop headers that carry credentials, request IDs or other per-run noise."""
    return {
        name: value
        for name, value in ((name.lower(), value) for name, value in headers.items())
        if name not in FILTERED_HEADERS
        and (
            not any(name.startswith(prefix) for prefix in FILTERED_HEADER_PREFIXES)
            or name in ALLOWED_HEADERS
            or any(name.startswith(prefix) for prefix in ALLOWED_HEADER_PREFIXES)
        )
    }


def _content_type(headers: dict[str, list[str]]) -> str:
    return next(iter(headers.get('content-type', [])), '')


def _decompress(body: bytes, headers: dict[str, list[str]]) -> bytes:
    """Inflate a body so it can be scrubbed (botocore hands over the wire bytes).

    `content-encoding` is only dropped once the body is actually inflated; anything left encoded
    is decoded by cassetter after the hook.
    """
    encoding = headers.get('content-encoding', [])
    if 'br' in encoding:
        body = cast('bytes', brotli.decompress(body))  # pyright: ignore[reportUnknownMemberType]
    elif 'gzip' in encoding or body[:2] == b'\x1f\x8b':
        try:
            body = gzip.decompress(body)
        except (gzip.BadGzipFile, zlib.error):
            return body
    else:
        return body
    headers.pop('content-encoding', None)
    return body


def _scrub_nested_fields(obj: Any) -> None:
    """Blank the `SCRUBBED_NESTED_JSON_FIELDS` strings wherever they sit in a parsed JSON body."""
    if isinstance(obj, dict):
        for key, value in cast('dict[Any, Any]', obj).items():
            if key in SCRUBBED_NESTED_JSON_FIELDS and isinstance(value, str):
                obj[key] = 'scrubbed'
            else:
                _scrub_nested_fields(value)
    elif isinstance(obj, list):
        for item in cast('list[Any]', obj):
            _scrub_nested_fields(item)


def scrub_json_body(body: bytes, fields: tuple[str, ...] = SCRUBBED_JSON_FIELDS) -> bytes:
    """Normalize smart characters and blank the credentials a JSON body may carry.

    Some endpoints (e.g. resumable file uploads) send a non-JSON body under an `application/json`
    content-type; keep the raw body rather than crashing the hook.
    """
    try:
        parsed: Any = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return body
    parsed = normalize_body(parsed)
    if is_str_dict(parsed):
        for field in fields:
            if parsed.get(field) is not None:
                parsed[field] = 'scrubbed'
        if isinstance(signed_url := parsed.get('signed_url'), str):
            parsed['signed_url'] = _SIGNED_URL_TOKEN.sub(r'\1=scrubbed', signed_url)
        if isinstance(parsed.get('livekit_url'), str) and isinstance(parsed.get('token'), str):
            parsed['livekit_url'] = 'wss://livekit.example'
            parsed['token'] = 'scrubbed'
    _scrub_nested_fields(parsed)
    return json.dumps(parsed).encode('utf-8')


def clear_access_programs(body: bytes | None, headers: dict[str, list[str]]) -> bytes | None:
    """Clear the recording account's `access_programs` from an OpenAI Responses body.

    The field sits at the top of a JSON response, and inside `response` in a streamed event. It becomes null, not a
    string, because the SDK expects an object there. A body that doesn't parse is kept as it came.
    """
    if not body or b'"access_programs"' not in body:
        return body
    if _content_type(headers).startswith('text/event-stream') or body.startswith((b'event:', b'data:')):
        return b'\n'.join(_clear_event_line(line) for line in body.split(b'\n'))
    if _content_type(headers).startswith('application/json'):
        return _clear_access_programs(body, None)
    return body


def _clear_event_line(line: bytes) -> bytes:
    if not line.startswith(b'data:'):
        return line
    cleared = _clear_access_programs(line[5:], 'response')
    return line if cleared == line[5:] else b'data: ' + cleared


def _clear_access_programs(text: bytes, inside: str | None) -> bytes:
    try:
        parsed: Any = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return text
    target = parsed.get(inside) if inside and is_str_dict(parsed) else parsed
    if not is_str_dict(target) or target.get('access_programs') is None:
        return text
    target['access_programs'] = None
    return json.dumps(parsed).encode('utf-8')


def scrub_form_credentials(body: bytes) -> bytes:
    """Redact credentials from an `application/x-www-form-urlencoded` body."""
    query_params = urllib.parse.parse_qs(body.decode('utf-8'))
    for key in SCRUBBED_FORM_FIELDS:
        if key in query_params:
            query_params[key] = ['scrubbed']
    return urllib.parse.urlencode(query_params, doseq=True).encode('utf-8')


def scrub_xml_credentials(body: bytes) -> bytes:
    """Redact AWS STS credentials from a `text/xml` body."""
    text = body.decode('utf-8')
    if '<Credentials>' not in text:
        return body
    text = re.sub(r'<AccessKeyId>[^<]+</AccessKeyId>', '<AccessKeyId>SCRUBBED</AccessKeyId>', text)
    text = re.sub(r'<SecretAccessKey>[^<]+</SecretAccessKey>', '<SecretAccessKey>SCRUBBED</SecretAccessKey>', text)
    text = re.sub(r'<SessionToken>[^<]+</SessionToken>', '<SessionToken>SCRUBBED</SessionToken>', text)
    text = re.sub(r'<Expiration>[^<]+</Expiration>', '<Expiration>2099-01-01T00:00:00Z</Expiration>', text)
    text = re.sub(r'<AssumedRoleId>[^<]+</AssumedRoleId>', '<AssumedRoleId>SCRUBBED</AssumedRoleId>', text)
    text = re.sub(r'<Arn>[^<]+</Arn>', '<Arn>SCRUBBED</Arn>', text)
    return text.encode('utf-8')


def scrub_body(
    body: bytes | None, headers: dict[str, list[str]], json_fields: tuple[str, ...] = SCRUBBED_JSON_FIELDS
) -> bytes | None:
    if not body:
        return body
    body = _decompress(body, headers)
    content_type = _content_type(headers)
    if content_type.startswith('application/json'):
        return scrub_json_body(body, json_fields)
    if content_type.startswith('application/x-www-form-urlencoded'):
        return scrub_form_credentials(body)
    if content_type == 'text/xml':
        return scrub_xml_credentials(body)
    # Codex SSE responses can omit the content-type header.
    if content_type.startswith('text/event-stream') or body.startswith((b'event:', b'data:')):
        scrubbed = _SAFETY_IDENTIFIER.sub(r'\1"scrubbed"', body.decode('utf-8')).encode('utf-8')
        return _scrub_event_stream_fields(scrubbed, json_fields)
    return body


def _scrub_event_stream_fields(body: bytes, json_fields: tuple[str, ...]) -> bytes:
    """Blank the named response fields in each `data:` JSON line of an event stream."""
    lines: list[bytes] = []
    for line in body.split(b'\n'):
        if not line.startswith(b'data:'):
            lines.append(line)
            continue
        try:
            parsed: Any = json.loads(line[5:])
        except (json.JSONDecodeError, UnicodeDecodeError):
            lines.append(line)
            continue
        if not is_str_dict(parsed):
            lines.append(line)
            continue
        changed = False
        for field in json_fields:
            if parsed.get(field) is not None:
                parsed[field] = 'scrubbed'
                changed = True
        lines.append(b'data: ' + json.dumps(parsed).encode('utf-8') if changed else line)
    return b'\n'.join(lines)


def before_record_request(request: RawRequest) -> RawRequest:
    parsed = urllib.parse.urlparse(request.uri)
    if (parsed.hostname, parsed.path) in SKIPPED_ENDPOINTS:
        raise SkipRecording
    request.uri = scrub_aws_account_id(request.uri)
    request.uri = scrub_cloudflare_account_id(request.uri)
    request.uri = scrub_vertex_project(request.uri)
    request.headers = _scrub_vertex_project_in_headers(filter_headers(request.headers))
    request.body = _scrub_vertex_project_in_body(scrub_body(request.body, request.headers))
    return request


def before_record_response(response: RawResponse) -> RawResponse:
    response.headers = _scrub_vertex_project_in_headers(filter_headers(response.headers))
    body = scrub_body(response.body, response.headers, SCRUBBED_JSON_FIELDS + SCRUBBED_RESPONSE_JSON_FIELDS)
    response.body = _scrub_vertex_project_in_body(clear_access_programs(body, response.headers))
    return response

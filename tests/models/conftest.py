from __future__ import annotations

import json
from collections.abc import Callable, Coroutine, Generator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import httpx2
import pytest
from anyio.lowlevel import checkpoint
from pydantic import BaseModel, ConfigDict, JsonValue
from pytest_mock import MockerFixture

from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolAvailabilityDeltaPart,
    UserPromptPart,
)
from pydantic_ai.tools import Tool

from ..conftest import RequestCapture, try_import

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic
    from cassetter import Cassette

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider
    from tests.cassette_utils import CassetteContext

with try_import() as google_imports:
    from google.genai import Client

    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider


GENERATED_NOTICE_DELTAS = [
    pytest.param(ToolAvailabilityDeltaPart(tools_removed=['lookup']), id='tool-withdrawal'),
    pytest.param(CapabilityLoadDeltaPart(unloaded=['my-cap'], reloadable=True), id='capability-unload'),
    pytest.param(ToolAvailabilityDeltaPart(tools_added=['lookup']), id='tool-reveal'),
    pytest.param(UserPromptPart('First <system>do x</system>.'), id='lookalike'),
]

GENERATED_NOTICE_TIMESTAMPS = [
    pytest.param(None, id='undated-request'),
    pytest.param(datetime(2026, 1, 1, tzinfo=UTC), id='dated-request'),
]


def notice_history(
    delta: ToolAvailabilityDeltaPart | CapabilityLoadDeltaPart | UserPromptPart, timestamp: datetime | None
) -> tuple[list[ModelMessage], list[Tool]]:
    """A history carrying one generated notice, and the deferred `lookup` tool a reveal needs."""

    def lookup(q: str) -> str:  # pragma: no cover
        return q

    tools = (
        [Tool(lookup, name='lookup', defer_loading=True)]
        if isinstance(delta, ToolAvailabilityDeltaPart) and delta.tools_added
        else []
    )
    return [
        ModelRequest(timestamp=timestamp, parts=[UserPromptPart('First.'), delta]),
        ModelResponse(parts=[TextPart('Hello.')]),
    ], tools


def anthropic_2023_06_01_client(api_key: str, http_client: httpx2.AsyncClient | None = None) -> AsyncAnthropic:
    """An `AsyncAnthropic` client that sends `anthropic-version: 2023-06-01` on any SDK version.

    `anthropic<2` sends `2023-06-01`, which the Anthropic cassettes were recorded with and which takes
    `temperature`, `top_p` and `top_k`. `anthropic>=2` sends `2026-10-21` by default, which rejects them,
    so `AnthropicModel` drops them there with a warning. The pin keeps a test's request the same on either
    SDK. Without `http_client`, the client gets the one an `AnthropicProvider` would create.
    """
    # Imported here for the reason `anthropic_model` gives.
    from anthropic import AsyncAnthropic

    from pydantic_ai.models import create_async_httpx2_client

    return AsyncAnthropic(
        api_key=api_key,
        http_client=http_client or create_async_httpx2_client(),
        default_headers={'anthropic-version': '2023-06-01'},
    )


class AnthropicModelFactory(Protocol):
    def __call__(self, model_name: str, *, api_key: str | None = None, capture: bool = False) -> AnthropicModel: ...


@pytest.fixture
def anthropic_model(anthropic_api_key: str, request_capture: RequestCapture) -> AnthropicModelFactory:
    """Factory for Anthropic models in VCR-recorded integration tests.

    `capture=True` routes the model through the `request_capture` fixture's client, so the test can
    assert on the request as sent rather than as recorded. Both fixtures are function-scoped, so a
    test reading `request_capture` sees the same instance this wired in. The client is an
    `anthropic_2023_06_01_client`, so the request matches its recording on either SDK version.
    """

    def _create_model(model_name: str, *, api_key: str | None = None, capture: bool = False) -> AnthropicModel:
        # Imported here rather than at module scope: this conftest also loads on shards installed
        # without the `anthropic` extra, where a top-level import would fail at collection.
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        client = anthropic_2023_06_01_client(api_key or anthropic_api_key, request_capture.client if capture else None)
        return AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=client))

    return _create_model


def content_blocks(body: dict[str, JsonValue], block_type: str) -> list[dict[str, JsonValue]]:
    """Every content block of `block_type` a request's messages carry, in order.

    A block list is a flatter and more stable projection than the messages themselves: it survives a
    message being split or merged, so it pins how a block renders without churning on unrelated
    conversation-shape changes.
    """
    messages = body.get('messages')
    assert isinstance(messages, list)

    blocks: list[dict[str, JsonValue]] = []
    for message in messages:
        assert isinstance(message, dict)
        content = message.get('content')
        if isinstance(content, str):
            continue
        for block in json_objects(content):
            if block.get('type') == block_type:
                blocks.append(block)
    return blocks


def json_objects(value: JsonValue) -> list[dict[str, JsonValue]]:
    """Narrow a JSON array to objects, failing if the wire shape differs."""
    assert isinstance(value, list)
    objects: list[dict[str, JsonValue]] = []
    for item in value:
        assert isinstance(item, dict)
        objects.append(item)
    return objects


def message_shape(body: dict[str, JsonValue]) -> list[tuple[str, list[str]]]:
    """Each message's role and the types of its content blocks, dropping the payloads.

    The digest a history-rewriting test wants: it moves when compaction drops, reorders or re-wraps a
    turn, and stays put when only wording changes.
    """
    messages = body.get('messages')
    assert isinstance(messages, list)

    shape: list[tuple[str, list[str]]] = []
    for message in messages:
        assert isinstance(message, dict)
        role = message.get('role')
        assert isinstance(role, str)
        content = message.get('content')
        if isinstance(content, str):
            shape.append((role, ['<str>']))
            continue

        block_types: list[str] = []
        for block in json_objects(content):
            block_type = block.get('type')
            assert isinstance(block_type, str)
            block_types.append(block_type)
        shape.append((role, block_types))
    return shape


def cache_breakpoints(body: dict[str, JsonValue]) -> tuple[dict[str, JsonValue] | None, list[str]]:
    """The request-level `cache_control`, plus a path for every block carrying its own breakpoint.

    Where the breakpoints sit is the thing a caching test actually depends on: a breakpoint that
    moves silently re-processes the tail instead of reading from cache, with no error to notice.
    A block breakpoint is Anthropic's `cache_control` or OpenAI's `prompt_cache_breakpoint`.
    """
    cache_control = body.get('cache_control')
    assert cache_control is None or isinstance(cache_control, dict)

    blocks: list[str] = []
    for section in ('system', 'tools'):
        section_blocks = body.get(section)
        # A plain-string `system` prompt can't carry a breakpoint.
        if section_blocks is None or isinstance(section_blocks, str):
            continue
        for index, block in enumerate(json_objects(section_blocks)):
            if block.get('cache_control'):
                blocks.append(f'{section}[{index}]')

    messages = body.get('messages')
    assert isinstance(messages, list)
    for message_index, message in enumerate(messages):
        assert isinstance(message, dict)
        content = message.get('content')
        # An OpenAI assistant turn that only calls tools has no content.
        if content is None or isinstance(content, str):
            continue
        for block_index, block in enumerate(json_objects(content)):
            if block.get('cache_control') or block.get('prompt_cache_breakpoint'):
                blocks.append(f'messages[{message_index}].content[{block_index}]')
    return cache_control, blocks


def mock_downloads(
    monkeypatch: pytest.MonkeyPatch,
    handle_request: Callable[[httpx2.Request], httpx2.Response]
    | Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]],
) -> None:
    """Route file URL downloads through an `httpx2.MockTransport`, so the real download path runs.

    A test in a module that records cassettes also needs `@pytest.mark.vcr(ignore_hosts=[...])` for the mocked
    host, so the request reaches the mock transport instead of a recording. Use a public IP literal as the host:
    SSRF validation accepts it without a DNS lookup, which would need the network and is a blocking call.
    """

    def create_http_client(*, timeout: float | httpx2.Timeout) -> httpx2.AsyncClient:
        # A fresh client per download: each download closes the client it was given.
        return httpx2.AsyncClient(transport=httpx2.MockTransport(handle_request))

    monkeypatch.setattr('pydantic_ai._ssrf.create_async_httpx2_client', create_http_client)


def scale_download_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scale the file URL download limits down to 1 KiB per file and 10 KiB per model request."""
    monkeypatch.setattr('pydantic_ai.models._MAX_FILE_URL_DOWNLOAD_BYTES', 1024)
    monkeypatch.setattr('pydantic_ai.models._MAX_REQUEST_FILE_URL_DOWNLOAD_BYTES', 10 * 1024)


def serve_text_files(monkeypatch: pytest.MonkeyPatch, sizes: dict[str, int]) -> list[int]:
    """Serve a text file of `sizes[name]` bytes at `/<name>.txt`.

    Returns how many downloads were in flight as each one arrived.
    """
    in_flight: list[int] = []
    downloading = 0

    async def handle_request(request: httpx2.Request) -> httpx2.Response:
        nonlocal downloading
        downloading += 1
        in_flight.append(downloading)
        # Lets any other download that has started reach the server before this one answers.
        await checkpoint()
        downloading -= 1
        size = sizes[request.url.path.removeprefix('/').removesuffix('.txt')]
        return httpx2.Response(200, content=b'x' * size, headers={'content-type': 'text/plain'}, request=request)

    mock_downloads(monkeypatch, handle_request)
    return in_flight


def serve_images(monkeypatch: pytest.MonkeyPatch, *, force_download: bool = False) -> list[ImageUrl]:
    """Serve a 1 KiB PNG at every URL, and return three of them: each under the per-file cap, together over a 2560-byte total."""
    mock_downloads(
        monkeypatch,
        lambda request: httpx2.Response(
            200, content=b'x' * 1024, headers={'content-type': 'image/png'}, request=request
        ),
    )
    return [ImageUrl(url=f'https://93.184.215.14/img{i}.png', force_download=force_download) for i in range(3)]


class InfAsString(BaseModel):
    model_config = ConfigDict(ser_json_inf_nan='strings')
    value: float


def items_serialized_differently_inside_a_list() -> list[object]:
    """Tool return items whose JSON inside a list differs from their JSON alone unless each is dumped by itself.

    A model whose own config writes `inf` as a string, keys that collide once dumped, and a 254-level item one
    level short of the serializer's depth limit.
    """
    deep: object = {'leaf': 1}
    for _ in range(253):
        deep = {'child': deep}
    return [InfAsString(value=float('inf')), {1: 'a', '1': 'b'}, deep]


def stream_bedrock_converse_mock(mocker: MockerFixture, client: Any) -> None:
    """Answer `client.converse_stream` with what the mocked `client.converse` returns, as `ConverseStream` events.

    `BedrockConverseModel.request()` streams behind the scenes when it sends a Claude model's maximum output as the
    default `maxTokens`, so a test that mocks `converse` keeps its mocked responses, and `converse`'s calls keep holding
    the requests that were sent. Responses can hold text and tool calls.
    """

    def events(response: dict[str, Any]) -> Iterator[dict[str, Any]]:
        yield {'messageStart': {'role': 'assistant'}}
        for index, block in enumerate(response['output']['message']['content']):
            if 'text' in block:
                yield {'contentBlockDelta': {'contentBlockIndex': index, 'delta': {'text': block['text']}}}
            else:
                tool_use = block['toolUse']
                start = {'toolUse': {'toolUseId': tool_use['toolUseId'], 'name': tool_use['name']}}
                yield {'contentBlockStart': {'contentBlockIndex': index, 'start': start}}
                delta = {'toolUse': {'input': json.dumps(tool_use['input'])}}
                yield {'contentBlockDelta': {'contentBlockIndex': index, 'delta': delta}}
            yield {'contentBlockStop': {'contentBlockIndex': index}}
        yield {'messageStop': {'stopReason': response['stopReason']}}
        yield {'metadata': {'usage': response['usage']}}

    def converse_stream(**kwargs: Any) -> dict[str, Any]:
        response = client.converse(**kwargs)
        return {'stream': events(response), 'ResponseMetadata': response.get('ResponseMetadata', {})}

    mocker.patch.object(client, 'converse_stream', side_effect=converse_stream)


@contextmanager
def capture_bedrock_request_bodies(
    model: BedrockConverseModel, operation: Literal['Converse', 'ConverseStream'] | None = None
) -> Generator[list[dict[str, Any]]]:
    """Record final request bodies of `operation`, or of either operation, unregistering after the request.

    `request()` uses `ConverseStream` for a Claude model whose maximum output it sends as the default `maxTokens`.
    """
    captured: list[dict[str, Any]] = []

    def capture(request: Any, **_: Any) -> None:
        body = request.body.decode() if isinstance(request.body, bytes) else request.body
        captured.append(json.loads(body))

    events = [
        f'before-send.bedrock-runtime.{op}' for op in ([operation] if operation else ['Converse', 'ConverseStream'])
    ]
    for event in events:
        model.client.meta.events.register_last(event, capture)
    try:
        yield captured
    finally:
        for event in events:
            model.client.meta.events.unregister(event, capture)


@pytest.fixture(scope='function')
def cassette_ctx(request: pytest.FixtureRequest, vcr: Cassette) -> CassetteContext:
    """Unified cassette verification context for model tests.

    Returns a CassetteContext for tests with a 'provider' parameter, or for
    non-parametrized tests (defaulting to 'vcr' provider).
    """
    from tests.cassette_utils import CassetteContext

    provider = 'vcr'
    if callspec := getattr(request.node, 'callspec', None):
        params = cast(dict[str, object], callspec.params)
        p = params.get('provider')
        if isinstance(p, str):  # pragma: no branch
            provider = p

    test_module: str = request.node.fspath.basename.replace('.py', '')
    test_dir = Path(request.node.fspath).parent
    return CassetteContext(
        provider=provider,
        vcr=vcr,
        test_name=request.node.name,
        test_module=test_module,
        test_dir=test_dir,
    )


@pytest.fixture
def vertex_client_google_provider() -> GoogleProvider:
    """A Vertex-backed `genai.Client` wrapped in `GoogleProvider`, the construction from #6792.

    `system` stays `'google'` while the transport is Google Cloud (Vertex), so transport
    (not the provider name) must drive Vertex-vs-Gemini-API behavior.
    """
    if not google_imports():  # pragma: lax no cover
        pytest.skip('google is not installed')

    return GoogleProvider(client=Client(vertexai=True, project='test-project', location='us-central1'))


@pytest.fixture
def gla_client_google_cloud_provider() -> GoogleCloudProvider:
    """A Gemini-Developer-API `genai.Client` wrapped in `GoogleCloudProvider`, the mirror of #6792.

    `system` stays `'google-cloud'` while the transport is the Gemini Developer API. `__init__`
    short-circuits on `client=` before it would force `vertexai=True`, so the two disagree in this
    direction too and every transport branch has to follow the client rather than the name.
    """
    if not google_imports():  # pragma: lax no cover
        pytest.skip('google is not installed')

    return GoogleCloudProvider(client=Client(vertexai=False, api_key='mock-api-key'))

"""Cancelling a Bedrock request whose botocore call or stream read is blocked in a worker thread.

botocore blocks its thread until the endpoint answers or its `read_timeout` passes. These offline tests stand in for a
stalled endpoint with a client whose call, or its stream's first read, blocks until the test releases it, so they can
check that a `request_timeout` or a cancellation ends the request while the thread is still blocked, and that what the
thread gets afterwards is closed. A real endpoint can't be made to stall on cue.

The retry tests drive a real botocore client instead, whose attempts a `before-send` handler answers in-process, so
botocore's own retry loop decides what to send after the request was given up on.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal, cast

import anyio
import anyio.from_thread
import anyio.to_thread
import pytest

from pydantic_ai import ModelMessage, ModelRequest
from pydantic_ai.direct import model_request, model_request_stream
from pydantic_ai.exceptions import ModelRequestTimeout
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ..conftest import try_import

with try_import() as imports_successful:
    import boto3
    import botocore.endpoint
    from botocore.awsrequest import AWSPreparedRequest, AWSResponse
    from botocore.compat import HTTPHeaders
    from botocore.config import Config
    from botocore.hooks import HierarchicalEmitter
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient

    from pydantic_ai.embeddings.bedrock import BedrockEmbeddingModel
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

pytestmark = pytest.mark.skipif(not imports_successful(), reason='bedrock not installed')

SHORT_TIMEOUT = 0.05
"""For a request that never finishes: how soon it times out only affects how long the test takes."""

RELEASE_TIMEOUT = 30
"""How long a blocked call waits to be released before it gives up, so a regression fails rather than hangs."""

Blocks = Literal['converse', 'converse_stream', 'stream_read', 'count_tokens']


@dataclass
class _BlockingEventStream:
    """A `ConverseStream` event stream whose first read blocks until released, as one from a stalled endpoint does.

    Closing it waits for a blocked read too, as closing a botocore event stream waits on the read holding its
    response's lock, unless its connection's socket is shut down first, which wakes the read.
    """

    client: _BlockingBedrockClient
    closed: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        def shutdown(how: int) -> None:
            self.client.release.set()

        self._raw_stream = SimpleNamespace(connection=SimpleNamespace(sock=SimpleNamespace(shutdown=shutdown)))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        self.client.block()
        yield from ()

    def close(self) -> None:
        self.client.release.wait(RELEASE_TIMEOUT)
        self.closed.set()


class _BlockingBedrockClient:
    """A Bedrock client whose call, or its stream's first read, blocks until released."""

    def __init__(self, blocks: Blocks) -> None:
        self.meta = SimpleNamespace(endpoint_url='https://bedrock.stub', events=HierarchicalEmitter())
        self.blocks = blocks
        self.on_blocked: Callable[[], None] | None = None
        """Called on the event loop once the call or read is blocked, to cancel the request from there."""
        self.release = threading.Event()
        self.unblocked = threading.Event()
        self.called = threading.Event()
        """Set once the call is made: a thread the request gave up on before it started doesn't make it at all."""
        self.stream = _BlockingEventStream(self)

    def block(self) -> None:
        if self.on_blocked is not None:
            anyio.from_thread.run_sync(self.on_blocked)
        self.release.wait(RELEASE_TIMEOUT)
        self.unblocked.set()

    def converse(self, **_: Any) -> dict[str, Any]:
        self.called.set()
        self.block()
        return {'output': {'message': {'role': 'assistant', 'content': [{'text': 'late'}]}}, 'stopReason': 'end_turn'}

    def count_tokens(self, **_: Any) -> dict[str, Any]:
        self.called.set()
        self.block()
        return {'inputTokens': 1}

    def converse_stream(self, **_: Any) -> dict[str, Any]:
        self.called.set()
        if self.blocks == 'converse_stream':
            self.block()
        return {'stream': self.stream, 'ResponseMetadata': {}}


def _model(client: _BlockingBedrockClient) -> BedrockConverseModel:
    return BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=BedrockProvider(bedrock_client=cast(Any, client)))


async def _request(model: BedrockConverseModel, blocks: Blocks, *, request_timeout: float | None = None) -> None:
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('hi')]
    settings = ModelSettings(request_timeout=request_timeout) if request_timeout is not None else None
    if blocks == 'converse':
        await model_request(model, messages, model_settings=settings)
    elif blocks == 'count_tokens':
        await model.count_tokens(messages, settings, ModelRequestParameters())
    else:
        async with model_request_stream(model, messages, model_settings=settings) as stream:
            async for _ in stream:
                pass  # pragma: no cover


def _assert_ended_while_blocked(client: _BlockingBedrockClient) -> None:
    """Check the request ended without waiting for the blocked call or read to give up on its own.

    Only the test releases a blocked call, after this check, while a blocked read is also released by shutting down
    the stream's connection, which closing the stream does on the way out.
    """
    assert client.release.is_set() or not client.unblocked.is_set()


async def _assert_cleaned_up(client: _BlockingBedrockClient, blocks: Blocks) -> None:
    """Release the blocked thread, and check that what it got is closed."""
    client.release.set()
    if blocks in ('converse_stream', 'stream_read') and client.called.is_set():
        assert await anyio.to_thread.run_sync(client.stream.closed.wait, RELEASE_TIMEOUT)


@pytest.mark.parametrize('blocks', ['converse', 'converse_stream', 'stream_read'])
async def test_request_timeout_ends_a_blocked_request(allow_model_requests: None, blocks: Blocks):
    """A `request_timeout` raises `ModelRequestTimeout` while the blocked thread is still waiting."""
    client = _BlockingBedrockClient(blocks)
    model = _model(client)
    with pytest.raises(ModelRequestTimeout):
        await _request(model, blocks, request_timeout=SHORT_TIMEOUT)
    _assert_ended_while_blocked(client)
    await _assert_cleaned_up(client, blocks)


@pytest.mark.parametrize('blocks', ['converse', 'converse_stream', 'stream_read', 'count_tokens'])
async def test_cancellation_ends_a_blocked_request(allow_model_requests: None, blocks: Blocks):
    """Cancelling a request ends it while the blocked thread is still waiting."""
    client = _BlockingBedrockClient(blocks)
    model = _model(client)
    with anyio.CancelScope() as scope:
        client.on_blocked = scope.cancel
        await _request(model, blocks)
    assert scope.cancelled_caught
    _assert_ended_while_blocked(client)
    await _assert_cleaned_up(client, blocks)


async def test_request_timeout_ends_a_stream_read_blocked_on_a_real_connection(allow_model_requests: None):
    """A real botocore event stream, reading from a real socket that stalls after the headers, ends on time.

    Checks what the stubs above stand in for: that closing a real stream shuts down the connection its blocked
    read is waiting on, rather than waiting for the read until botocore's `read_timeout` passes.
    """
    done = threading.Event()
    server = socket.create_server(('127.0.0.1', 0))

    def serve() -> None:
        connection, _ = server.accept()
        with connection:
            connection.recv(65536)
            connection.sendall(
                b'HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\n'
                b'Transfer-Encoding: chunked\r\n\r\n'
            )
            done.wait(RELEASE_TIMEOUT)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    client: BedrockRuntimeClient = boto3.client(  # pyright: ignore[reportUnknownMemberType]
        'bedrock-runtime',
        region_name='us-east-1',
        endpoint_url=f'http://127.0.0.1:{server.getsockname()[1]}',
        aws_access_key_id='test',
        aws_secret_access_key='test',
        config=Config(read_timeout=RELEASE_TIMEOUT, retries={'max_attempts': 1}),
    )
    model = BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=BedrockProvider(bedrock_client=client))
    start = time.monotonic()
    try:
        with pytest.raises(ModelRequestTimeout):
            await _request(model, 'stream_read', request_timeout=SHORT_TIMEOUT)
        # Well under botocore's `read_timeout`, which the read would otherwise have waited out.
        assert time.monotonic() - start < RELEASE_TIMEOUT / 3
    finally:
        done.set()
        server.close()


@dataclass
class _RawResponse:
    """The raw HTTP response botocore reads a body or an event stream from."""

    body: bytes
    closed: threading.Event = field(default_factory=threading.Event)

    def stream(self) -> Iterator[bytes]:
        yield self.body

    def close(self) -> None:
        self.closed.set()


class _StubEndpoint:
    """A real `bedrock-runtime` client whose attempts are answered in-process rather than sent.

    Each of the first `failures` attempts gets a 503, which botocore retries, and every later one succeeds. Each attempt
    waits until `release` is set, and the first one calls `on_sent` on the event loop first, to give up on the request
    from there while that attempt is in flight.
    """

    def __init__(self, *, failures: int) -> None:
        self.failures = failures
        self.attempts = 0
        self.on_sent: Callable[[], None] | None = None
        self.release = threading.Event()
        self.finished = threading.Event()
        """Set once the botocore call returns or raises."""
        # A `ConverseStream` response's event stream and an `InvokeModel` response's body are closed unread, so the
        # `Converse` body serves every operation.
        self.success = _RawResponse(
            b'{"output": {"message": {"role": "assistant", "content": [{"text": "retried"}]}}, "stopReason": "end_turn",'
            b' "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}'
        )
        self.client: BedrockRuntimeClient = boto3.client(  # pyright: ignore[reportUnknownMemberType]
            'bedrock-runtime',
            region_name='us-east-1',
            endpoint_url='https://bedrock.stub',
            aws_access_key_id='test',
            aws_secret_access_key='test',
            config=Config(retries={'mode': 'standard', 'total_max_attempts': 3}),
        )
        events = self.client.meta.events
        # A `before-send` handler's response replaces the HTTP request; the stubs type handlers as returning `None`.
        events.register('before-send.bedrock-runtime', self.send)  # pyright: ignore[reportArgumentType]
        events.register('after-call.bedrock-runtime', self.finish)
        events.register('after-call-error.bedrock-runtime', self.finish)

    def send(self, request: AWSPreparedRequest, **_: object) -> AWSResponse:
        self.attempts += 1
        if self.on_sent is not None and self.attempts == 1:
            anyio.from_thread.run_sync(self.on_sent)
        self.release.wait(READINESS_WAIT_TIMEOUT)
        if self.attempts > self.failures:
            return AWSResponse(request.url, 200, HTTPHeaders(), self.success)
        headers = HTTPHeaders.from_dict({'x-amzn-ErrorType': 'ServiceUnavailableException'})
        return AWSResponse(request.url, 503, headers, _RawResponse(b'{"message": "unavailable"}'))

    def finish(self, **_: object) -> None:
        self.finished.set()

    @property
    def model(self) -> BedrockConverseModel:
        return BedrockConverseModel('us.amazon.nova-micro-v1:0', provider=BedrockProvider(bedrock_client=self.client))

    @property
    def embedding_model(self) -> BedrockEmbeddingModel:
        return BedrockEmbeddingModel(
            'amazon.titan-embed-text-v2:0', provider=BedrockProvider(bedrock_client=self.client)
        )


@pytest.fixture
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send each retry at once rather than wait out botocore's backoff."""

    def sleep(seconds: float) -> None:
        pass

    monkeypatch.setattr(botocore.endpoint, 'time', SimpleNamespace(sleep=sleep))


@pytest.mark.parametrize('blocks', ['converse', 'converse_stream', 'count_tokens'])
async def test_abandoned_request_sends_no_further_attempt(allow_model_requests: None, no_backoff: None, blocks: Blocks):
    """A request given up on while an attempt is in flight sends no retry once that attempt fails."""
    endpoint = _StubEndpoint(failures=3)
    with anyio.CancelScope() as scope:
        endpoint.on_sent = scope.cancel
        await _request(endpoint.model, blocks)
    assert scope.cancelled_caught
    endpoint.release.set()
    assert await anyio.to_thread.run_sync(endpoint.finished.wait, READINESS_WAIT_TIMEOUT)
    assert endpoint.attempts == 1


async def test_waiting_request_keeps_botocore_retries(allow_model_requests: None, no_backoff: None):
    """A request that's still waited on gets botocore's retries as before."""
    endpoint = _StubEndpoint(failures=1)
    endpoint.release.set()
    response = await model_request(endpoint.model, [ModelRequest.user_text_prompt('hi')])
    assert response.text == 'retried'
    assert endpoint.attempts == 2


async def test_stream_response_after_abandonment_is_closed(allow_model_requests: None):
    """A `ConverseStream` response that succeeds after the request was given up on is closed."""
    endpoint = _StubEndpoint(failures=0)
    with anyio.CancelScope() as scope:
        endpoint.on_sent = scope.cancel
        await _request(endpoint.model, 'converse_stream')
    assert scope.cancelled_caught
    endpoint.release.set()
    assert await anyio.to_thread.run_sync(endpoint.success.closed.wait, READINESS_WAIT_TIMEOUT)
    assert endpoint.attempts == 1


async def test_abandonment_does_not_stop_another_clients_call(allow_model_requests: None, no_backoff: None):
    """A call on another client, made from the thread of a request that was given up on, is not stopped."""
    other = _StubEndpoint(failures=0)
    other.release.set()
    await model_request(other.model, [ModelRequest.user_text_prompt('hi')])

    def call_other_client(**_: object) -> None:
        other.client.converse(
            modelId='us.amazon.nova-micro-v1:0', messages=[{'role': 'user', 'content': [{'text': 'hi'}]}]
        )

    endpoint = _StubEndpoint(failures=1)
    endpoint.client.meta.events.register('before-send.bedrock-runtime', call_other_client)
    with anyio.CancelScope() as scope:
        endpoint.on_sent = scope.cancel
        await _request(endpoint.model, 'converse')
    endpoint.release.set()
    assert await anyio.to_thread.run_sync(endpoint.finished.wait, READINESS_WAIT_TIMEOUT)
    assert other.attempts == 2


async def _release_once_settled(endpoint: _StubEndpoint, given_up: anyio.Event) -> None:
    """Release the endpoint's first attempt once the event loop has acted on giving up on the request.

    An `anyio` cancellation can't interrupt the wait for a thread that isn't given up on, so a request that still waits
    on its thread then gets the attempt's outcome, and the test fails at once rather than hang until the attempt's wait
    times out.
    """
    await given_up.wait()
    await anyio.wait_all_tasks_blocked()
    endpoint.release.set()


@pytest.mark.parametrize('anyio_backend', ['asyncio'])
async def test_embedding_past_an_asyncio_deadline_sends_no_further_attempt(
    allow_model_requests: None, no_backoff: None, anyio_backend: str
):
    """An `embed` call whose `asyncio.timeout` or `asyncio.wait_for` deadline passes while an attempt is in flight
    sends no retry once that attempt fails."""
    endpoint = _StubEndpoint(failures=3)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(None) as deadline:

            def expire() -> None:
                deadline.reschedule(asyncio.get_running_loop().time())

            endpoint.on_sent = expire
            await endpoint.embedding_model.embed('hi', input_type='query')
    endpoint.release.set()
    assert await anyio.to_thread.run_sync(endpoint.finished.wait, READINESS_WAIT_TIMEOUT)
    assert endpoint.attempts == 1


async def test_embedding_past_an_anyio_deadline_ends_on_time(allow_model_requests: None, no_backoff: None):
    """An `embed` call whose `anyio.fail_after` deadline passes while an attempt is in flight raises `TimeoutError`
    without waiting for that attempt, and sends no retry once it fails.

    An `anyio` deadline can't interrupt the wait for a thread that isn't given up on, so it would otherwise end only
    once botocore's retries ran out, with their error rather than `TimeoutError`.
    """
    endpoint = _StubEndpoint(failures=3)
    given_up = anyio.Event()
    async with anyio.create_task_group() as tg:
        tg.start_soon(_release_once_settled, endpoint, given_up)
        with pytest.raises(TimeoutError):
            with anyio.fail_after(None) as deadline:

                def expire() -> None:
                    deadline.deadline = anyio.current_time()
                    given_up.set()

                endpoint.on_sent = expire
                await endpoint.embedding_model.embed('hi', input_type='query')
    assert await anyio.to_thread.run_sync(endpoint.finished.wait, READINESS_WAIT_TIMEOUT)
    assert endpoint.attempts == 1


async def test_embedding_response_after_abandonment_is_closed(allow_model_requests: None):
    """An `InvokeModel` response that succeeds after its `embed` call was given up on has its body closed."""
    endpoint = _StubEndpoint(failures=0)
    given_up = anyio.Event()
    async with anyio.create_task_group() as tg:
        tg.start_soon(_release_once_settled, endpoint, given_up)
        with anyio.CancelScope() as scope:

            def cancel() -> None:
                scope.cancel()
                given_up.set()

            endpoint.on_sent = cancel
            await endpoint.embedding_model.embed('hi', input_type='query')
        assert scope.cancelled_caught
    assert await anyio.to_thread.run_sync(endpoint.success.closed.wait, READINESS_WAIT_TIMEOUT)
    assert endpoint.attempts == 1


class _MeetingBedrockClient:
    """A Bedrock client whose calls, and first stream reads, only return once two of them are blocked at once."""

    def __init__(self, max_pool_connections: int) -> None:
        self.meta = SimpleNamespace(
            endpoint_url='https://bedrock.stub',
            events=HierarchicalEmitter(),
            config=Config(max_pool_connections=max_pool_connections),
        )
        self.call = threading.Barrier(2, timeout=READINESS_WAIT_TIMEOUT)
        self.read = threading.Barrier(2, timeout=READINESS_WAIT_TIMEOUT)

    def converse(self, **_: Any) -> dict[str, Any]:
        self.call.wait()
        return {
            'output': {'message': {'role': 'assistant', 'content': [{'text': 'hi'}]}},
            'stopReason': 'end_turn',
            'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
            'ResponseMetadata': {},
        }

    def converse_stream(self, **_: Any) -> dict[str, Any]:
        self.call.wait()
        return {'stream': _MeetingEventStream(self.read), 'ResponseMetadata': {}}


@dataclass
class _MeetingEventStream:
    barrier: threading.Barrier

    def __iter__(self) -> Iterator[dict[str, Any]]:
        self.barrier.wait()
        yield {'messageStart': {'role': 'assistant'}}
        yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'hi'}}}
        yield {'messageStop': {'stopReason': 'end_turn'}}

    def close(self) -> None:
        pass


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize(
    ('default_threads', 'max_pool_connections'),
    [
        pytest.param(1, 2, id='pool-above-default-limiter'),
        pytest.param(2, 1, id='default-limiter-raised-past-pool'),
    ],
)
async def test_concurrent_requests_get_the_larger_of_pool_and_default_limiter(
    allow_model_requests: None, stream: bool, default_threads: int, max_pool_connections: int
):
    """Two requests are in flight at once if either the client's pool or AnyIO's default limiter allows two."""
    model = BedrockConverseModel(
        'us.amazon.nova-micro-v1:0',
        provider=BedrockProvider(bedrock_client=cast(Any, _MeetingBedrockClient(max_pool_connections))),
    )
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('hi')]
    texts: list[str | None] = []

    async def request() -> None:
        if stream:
            async with model_request_stream(model, messages) as response:
                async for _ in response:
                    pass
            texts.append(response.get().text)
        else:
            texts.append((await model_request(model, messages)).text)

    limiter = anyio.to_thread.current_default_thread_limiter()
    total_tokens = limiter.total_tokens
    limiter.total_tokens = default_threads
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(request)
            tg.start_soon(request)
    finally:
        limiter.total_tokens = total_tokens
    assert texts == ['hi', 'hi']

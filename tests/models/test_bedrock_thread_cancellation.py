"""Bedrock worker threads: cancelling a request blocked in a botocore call or stream read, and how many requests a client's pool lets run at once.

botocore blocks its thread until the endpoint answers or its `read_timeout` passes. These offline tests stand in for a
stalled endpoint with a client whose call, or its stream's first read, blocks until the test releases it, so they can
check that a `request_timeout` or a cancellation ends the request while the thread is still blocked, and that what the
thread gets afterwards is closed. A real endpoint can't be made to stall on cue.

The retry tests drive a real botocore client instead, whose attempts a `before-send` handler answers in-process, so
botocore's own retry loop decides what to send after the request was given up on.
"""

from __future__ import annotations

import asyncio
import io
import socket
import threading
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import MagicMock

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
    from pydantic_ai.models.bedrock import BedrockConverseModel, _thread_limiter  # pyright: ignore[reportPrivateUsage]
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

    def __init__(self, blocks: Blocks, max_pool_connections: int = 10) -> None:
        self.meta = SimpleNamespace(
            endpoint_url='https://bedrock.stub',
            events=HierarchicalEmitter(),
            config=Config(max_pool_connections=max_pool_connections),
        )
        self.blocks = blocks
        self.on_blocked: Callable[[], None] | None = None
        """Called on the event loop once the call or read is blocked, to cancel the request from there."""
        self.release = threading.Event()
        self.unblocked = threading.Event()
        self.called = threading.Event()
        """Set once the call is made: a thread the request gave up on before it started doesn't make it at all."""
        self.stream = _BlockingEventStream(self)
        self.streams: list[_BlockingEventStream] = [self.stream]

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
        stream = _BlockingEventStream(self)
        self.streams.append(stream)
        self.stream = stream
        return {'stream': stream, 'ResponseMetadata': {}}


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
    """A Bedrock client whose calls, and first stream reads, only return once `parties` of them are blocked at once."""

    def __init__(self, max_pool_connections: int, parties: int) -> None:
        self.meta = SimpleNamespace(
            endpoint_url='https://bedrock.stub',
            events=HierarchicalEmitter(),
            config=Config(max_pool_connections=max_pool_connections),
        )
        self.call = threading.Barrier(parties, timeout=RELEASE_TIMEOUT)
        self.read = threading.Barrier(parties, timeout=RELEASE_TIMEOUT)

    def converse(self, **_: object) -> dict[str, object]:
        self.call.wait()
        return {
            'output': {'message': {'role': 'assistant', 'content': [{'text': 'hi'}]}},
            'stopReason': 'end_turn',
            'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
            'ResponseMetadata': {},
        }

    def converse_stream(self, **_: object) -> dict[str, object]:
        self.call.wait()
        return {'stream': _MeetingEventStream(self.read), 'ResponseMetadata': {}}

    def invoke_model(self, **_: object) -> dict[str, object]:
        self.call.wait()
        return {'body': io.BytesIO(b'{"embedding": [0.1, 0.2]}'), 'ResponseMetadata': {}}


@dataclass
class _MeetingEventStream:
    barrier: threading.Barrier

    def __iter__(self) -> Iterator[dict[str, object]]:
        self.barrier.wait()
        yield {'messageStart': {'role': 'assistant'}}
        yield {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'hi'}}}
        yield {'messageStop': {'stopReason': 'end_turn'}}

    def close(self) -> None:
        pass


class _GatedBedrockClient:
    """A Bedrock client whose `converse` calls block until released, recording how many were blocked at once."""

    def __init__(self, max_pool_connections: int, reached_target: int) -> None:
        self.meta = SimpleNamespace(
            endpoint_url='https://bedrock.stub',
            events=HierarchicalEmitter(),
            config=Config(max_pool_connections=max_pool_connections),
        )
        self.release = threading.Event()
        self.reached_target = reached_target
        self.on_reached: Callable[[], None] | None = None
        """Called on the event loop once `reached_target` calls are blocked at once."""
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def converse(self, **_: object) -> dict[str, object]:
        reached = False
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            reached = self.active >= self.reached_target
        if reached and self.on_reached is not None:
            anyio.from_thread.run_sync(self.on_reached)
        self.release.wait(READINESS_WAIT_TIMEOUT)
        with self._lock:
            self.active -= 1
        return {
            'output': {'message': {'role': 'assistant', 'content': [{'text': 'hi'}]}},
            'stopReason': 'end_turn',
            'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
            'ResponseMetadata': {},
        }


def _as_client(stand_in: object) -> BedrockRuntimeClient:
    """Pass a stand-in, which has only the members its test uses, where a Bedrock client is expected."""
    return stand_in  # pyright: ignore[reportReturnType]


@contextmanager
def _default_thread_tokens(tokens: int) -> Generator[None]:
    limiter = anyio.to_thread.current_default_thread_limiter()
    total_tokens = limiter.total_tokens
    limiter.total_tokens = tokens
    try:
        yield
    finally:
        limiter.total_tokens = total_tokens


@pytest.mark.parametrize(
    ('default_threads', 'max_pool_connections', 'expected'),
    [
        pytest.param(40, 10, None, id='pool-below-default'),
        pytest.param(40, 40, None, id='pool-equal-to-default'),
        pytest.param(40, 41, 41, id='pool-just-above-default'),
        pytest.param(40, 100, 100, id='pool-above-default'),
        pytest.param(100, 100, None, id='default-raised-to-pool'),
        pytest.param(150, 100, None, id='default-raised-past-pool'),
        pytest.param(41, 100, 100, id='default-raised-still-below-pool'),
        pytest.param(39, 100, None, id='default-lowered-just-below-40'),
        pytest.param(10, 100, None, id='default-lowered-below-40'),
        pytest.param(1, 2, None, id='default-lowered-to-one'),
    ],
)
async def test_thread_limiter_size(default_threads: int, max_pool_connections: int, expected: int | None):
    """A dedicated limiter of the pool size exists only when the default limiter is at least 40 and below the pool.

    Not a VCR test: it reads the private sizing helper at limiter sizes no recording exercises."""

    client = _as_client(_MeetingBedrockClient(max_pool_connections, parties=1))
    with _default_thread_tokens(default_threads):
        limiter = _thread_limiter(client)
    assert limiter is None if expected is None else limiter is not None and limiter.total_tokens == expected


def test_thread_limiter_is_per_client_and_cached():
    """The same client on one event loop keeps one limiter; a different client gets its own.

    Not a VCR test: it reads the private sizing helper, which no recording reaches."""

    first = _as_client(_MeetingBedrockClient(100, parties=1))
    second = _as_client(_MeetingBedrockClient(100, parties=1))

    async def main() -> None:
        limiter = _thread_limiter(first)
        assert limiter is not None
        assert _thread_limiter(first) is limiter
        other = _thread_limiter(second)
        assert other is not None and other is not limiter and other.total_tokens == 100

    asyncio.run(main())


def test_thread_limiter_is_per_event_loop():
    """Each event loop gets its own limiter for the same client.

    Not a VCR test: it reads the private sizing helper, which no recording reaches."""

    client = _as_client(_MeetingBedrockClient(100, parties=1))
    limiters: list[object] = []

    async def main() -> None:
        limiters.append(_thread_limiter(client))

    asyncio.run(main())
    asyncio.run(main())
    assert limiters[0] is not None and limiters[1] is not None and limiters[0] is not limiters[1]


async def test_thread_limiter_created_after_default_is_raised():
    """The default limiter's size is read on every call: raising it to 40 or more creates the client's limiter,
    and lowering it below 40 again puts the client back on the shared limiter.

    Not a VCR test: it reads the private sizing helper, which no recording reaches.
    """

    client = _as_client(_MeetingBedrockClient(100, parties=1))
    with _default_thread_tokens(10):
        assert _thread_limiter(client) is None
    with _default_thread_tokens(40):
        limiter = _thread_limiter(client)
        assert limiter is not None and limiter.total_tokens == 100
    with _default_thread_tokens(10):
        assert _thread_limiter(client) is None


@pytest.mark.parametrize('stream', [False, True])
async def test_concurrent_requests_use_pool_sized_limiter(allow_model_requests: None, stream: bool):
    """41 requests are blocked at once when the client's pool is 41 and the default limiter is 40.

    Not a VCR test: a recording cannot hold 41 calls blocked at once."""
    parties = 41
    client = _MeetingBedrockClient(max_pool_connections=parties, parties=parties)
    model = BedrockConverseModel(
        'us.amazon.nova-micro-v1:0', provider=BedrockProvider(bedrock_client=_as_client(client))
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

    with _default_thread_tokens(40):
        async with anyio.create_task_group() as tg:
            for _ in range(parties):
                tg.start_soon(request)
    assert texts == ['hi'] * parties


async def test_concurrent_embeddings_use_pool_sized_limiter(allow_model_requests: None):
    """41 embedding calls are blocked at once when the client's pool is 41 and the default limiter is 40.

    Not a VCR test: a recording cannot hold 41 calls blocked at once."""
    parties = 41
    client = _MeetingBedrockClient(max_pool_connections=parties, parties=parties)
    model = BedrockEmbeddingModel(
        'amazon.titan-embed-text-v2:0', provider=BedrockProvider(bedrock_client=_as_client(client))
    )
    embeddings: list[list[float]] = []

    async def embed() -> None:
        assert (await model.embed('hi', input_type='query')).embeddings == [[0.1, 0.2]]
        embeddings.append([0.1, 0.2])

    with _default_thread_tokens(40):
        async with anyio.create_task_group() as tg:
            for _ in range(parties):
                tg.start_soon(embed)
    assert len(embeddings) == parties


@pytest.mark.parametrize(
    ('default_threads', 'max_pool_connections', 'parties', 'expected_max_active'),
    [
        pytest.param(1, 100, 2, 1, id='default-lowered-below-40-large-pool'),
        pytest.param(2, 1, 3, 2, id='default-raised-past-pool'),
        pytest.param(2, 10, 3, 2, id='pool-at-or-below-40'),
    ],
)
async def test_concurrent_requests_stay_on_default_limiter(
    allow_model_requests: None, default_threads: int, max_pool_connections: int, parties: int, expected_max_active: int
):
    """Requests never block at once beyond the shared default limiter in these configurations.

    Not a VCR test: it asserts how many stub calls block at once, which no recording holds."""
    client = _GatedBedrockClient(max_pool_connections, reached_target=expected_max_active)
    model = BedrockConverseModel(
        'us.amazon.nova-micro-v1:0', provider=BedrockProvider(bedrock_client=_as_client(client))
    )
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('hi')]

    async def request() -> None:
        await model_request(model, messages)

    reached = anyio.Event()
    client.on_reached = reached.set
    default_limiter = anyio.to_thread.current_default_thread_limiter()
    with _default_thread_tokens(default_threads):
        async with anyio.create_task_group() as tg:
            for _ in range(expected_max_active):
                tg.start_soon(request)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await reached.wait()
            for _ in range(parties - expected_max_active):
                tg.start_soon(request)
            # Wait until every surplus request is queued on the limiter, so a limiter that is too large
            # (which would start it instead) fails here rather than passing by thread scheduling.
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while default_limiter.statistics().tasks_waiting < parties - expected_max_active:
                    await anyio.lowlevel.checkpoint()
            client.release.set()
    assert client.max_active == expected_max_active


def _release_borrowers(limiter: anyio.CapacityLimiter, borrowers: list[object]) -> None:
    for borrower in borrowers:
        limiter.release_on_behalf_of(borrower)


async def test_cancelled_large_pool_cleanup_runs_on_shared_limiter(allow_model_requests: None):
    """Cleanup for 41 blocked streams on a large-pool client runs on the shared limiter, not the client's.

    The streams' reads and calls use the client's own limiter, but closing a cancelled stream runs on
    AnyIO's default limiter: with every shared thread borrowed, the cleanups queue there, and all of them
    complete once the shared threads are released, with no request hanging or leaking its stream.

    Not a VCR test: it borrows every shared thread and orders 41 blocked reads and their cleanups by events.
    """
    parties = 41
    client = _BlockingBedrockClient('stream_read', max_pool_connections=parties)
    model = _model(client)
    default_limiter = anyio.to_thread.current_default_thread_limiter()
    borrowed = int(default_limiter.total_tokens)
    borrowers = [object() for _ in range(borrowed)]
    for borrower in borrowers:
        default_limiter.acquire_on_behalf_of_nowait(borrower)
    released = 0
    blocked = anyio.Event()
    blocked_count = 0
    scope_holder: dict[str, anyio.CancelScope] = {}

    def on_blocked() -> None:
        nonlocal blocked_count
        blocked_count += 1
        if blocked_count == parties:
            blocked.set()
            scope_holder['scope'].cancel()

    client.on_blocked = on_blocked

    async def runner() -> None:
        with anyio.CancelScope() as scope:
            scope_holder['scope'] = scope
            async with anyio.create_task_group() as tg:
                for _ in range(parties):
                    tg.start_soon(_request, model, 'stream_read')
        assert scope.cancelled_caught

    try:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(runner)
                await blocked.wait()
                while default_limiter.statistics().tasks_waiting < 1:
                    await anyio.lowlevel.checkpoint()
                _release_borrowers(default_limiter, borrowers)
                released = borrowed
    finally:
        _release_borrowers(default_limiter, borrowers[released:])
    assert blocked_count == parties
    assert len(client.streams) == parties + 1
    assert all(stream.closed.is_set() for stream in client.streams[1:])


class _ObservedStreamClient(_MeetingBedrockClient):
    """A large-pool client that calls `on_read` from the thread reading each event of its stream."""

    def __init__(self) -> None:
        super().__init__(max_pool_connections=100, parties=1)
        self.on_read: Callable[[], None] | None = None

    def converse_stream(self, **_: object) -> dict[str, object]:
        return {'stream': _ObservedEventStream(self), 'ResponseMetadata': {}}


@dataclass
class _ObservedEventStream:
    client: _ObservedStreamClient

    def __iter__(self) -> Iterator[dict[str, object]]:
        events: list[dict[str, object]] = [
            {'messageStart': {'role': 'assistant'}},
            {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'h'}}},
            {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'i'}}},
            {'messageStop': {'stopReason': 'end_turn'}},
        ]
        for event in events:
            if self.client.on_read is not None:
                anyio.from_thread.run_sync(self.client.on_read)
            yield event

    def close(self) -> None:
        pass


async def test_open_stream_keeps_its_limiter_when_default_is_lowered(allow_model_requests: None):
    """Reads after the default is lowered below 40 still take their token from the limiter the stream opened with.

    Not a VCR test: a recording cannot show which limiter a read takes its token from."""
    client = _ObservedStreamClient()
    model = BedrockConverseModel(
        'us.amazon.nova-micro-v1:0', provider=BedrockProvider(bedrock_client=_as_client(client))
    )
    borrowed: list[tuple[float, float]] = []

    with _default_thread_tokens(40):
        own = _thread_limiter(_as_client(client))
        assert own is not None
        shared = anyio.to_thread.current_default_thread_limiter()

        def record() -> None:
            borrowed.append((own.borrowed_tokens, shared.borrowed_tokens))

        client.on_read = record
        async with model_request_stream(model, [ModelRequest.user_text_prompt('hi')]) as response:
            reads_to_open = len(borrowed)
            with _default_thread_tokens(10):
                async for _ in response:
                    pass

    later_reads = borrowed[reads_to_open:]
    assert later_reads
    assert later_reads == [(1, 0)] * len(later_reads)
    assert response.get().text == 'hi'


async def test_bedrock_stand_in_client_without_config(allow_model_requests: None):
    """A request goes through a stand-in client whose `meta` has no `config`.

    Not a VCR test: a recording needs a real boto3 client, which always has `meta.config`.
    """
    client = MagicMock()
    client.meta = SimpleNamespace(endpoint_url='https://bedrock.stub', events=HierarchicalEmitter())
    client.converse.return_value = {
        'output': {'message': {'role': 'assistant', 'content': [{'text': 'hi'}]}},
        'stopReason': 'end_turn',
        'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
        'ResponseMetadata': {},
    }
    model = BedrockConverseModel(
        'us.amazon.nova-micro-v1:0', provider=BedrockProvider(bedrock_client=_as_client(client))
    )

    response = await model_request(model, [ModelRequest.user_text_prompt('hi')])

    assert response.text == 'hi'


class _StandInConverse:
    __slots__ = ()

    def converse(self, **_: object) -> dict[str, object]:
        return {
            'output': {'message': {'role': 'assistant', 'content': [{'text': 'hi'}]}},
            'stopReason': 'end_turn',
            'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
            'ResponseMetadata': {},
        }


@dataclass
class _UnhashableStandIn(_StandInConverse):
    meta: SimpleNamespace


@dataclass(slots=True, eq=False)
class _NotWeakReferenceableStandIn(_StandInConverse):
    meta: SimpleNamespace


@pytest.mark.parametrize('client_type', [_UnhashableStandIn, _NotWeakReferenceableStandIn])
async def test_bedrock_stand_in_client_without_limiter_key(
    allow_model_requests: None, client_type: type[_UnhashableStandIn] | type[_NotWeakReferenceableStandIn]
):
    """A request goes through a large-pool stand-in client that can't be hashed or weakly referenced.

    Not a VCR test: a recording needs a real boto3 client, which can be both.
    """
    client = client_type(
        SimpleNamespace(
            endpoint_url='https://bedrock.stub',
            events=HierarchicalEmitter(),
            config=SimpleNamespace(max_pool_connections=100),
        )
    )
    model = BedrockConverseModel(
        'us.amazon.nova-micro-v1:0', provider=BedrockProvider(bedrock_client=_as_client(client))
    )

    response = await model_request(model, [ModelRequest.user_text_prompt('hi')])

    assert response.text == 'hi'

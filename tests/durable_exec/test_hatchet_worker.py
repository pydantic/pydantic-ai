"""The Hatchet test fixtures' own helpers."""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import socketserver
import struct
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field

import pytest

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..conftest import try_import

with try_import() as imports_successful:
    import grpc._common
    import h2.config
    import h2.connection
    import h2.events
    import hatchet_sdk.worker.worker
    from google.protobuf import struct_pb2
    from hatchet_sdk import ClientConfig
    from hatchet_sdk.config import ClientTLSConfig
    from hatchet_sdk.connection import new_conn

    from . import hatchet_worker
    from .hatchet_worker import embedded_hatchet_worker, reporting_undecodable_replies, uncompressed_replies

pytestmark = pytest.mark.skipif(not imports_successful(), reason='hatchet-sdk not installed')


def test_an_undecodable_reply_is_logged_with_its_bytes(caplog: pytest.LogCaptureFixture) -> None:
    """A reply grpc can't decode still decodes to `None`, and its bytes are logged; a decodable one passes through.

    Not a VCR test: it calls grpc's own deserialization hook, which the fixture wraps, with bytes it can and can't
    parse, as no recorded exchange with the engine has produced a corrupt reply.
    """
    valid = struct_pb2.Value(string_value='ok').SerializeToString()
    with reporting_undecodable_replies(), caplog.at_level(logging.ERROR):
        # Looked up inside, as grpc does at each call, to get the wrapped function.
        deserialize = grpc._common.deserialize
        assert deserialize(valid, struct_pb2.Value.FromString) == struct_pb2.Value(string_value='ok')
        assert deserialize(b'\x1f\x8b\xff', struct_pb2.Value.FromString) is None

    [record] = [record for record in caplog.records if record.name.endswith('hatchet_worker')]
    message = record.getMessage()
    assert message.startswith('Undecodable gRPC reply for ')
    assert '3 bytes, gzip magic True, head 1f8bff, tail 1f8bff' in message


@dataclass
class _Engine:
    address: str
    request_encodings: list[bytes | None] = field(default_factory=list[bytes | None])
    """The `grpc-encoding` of each request received."""


@contextmanager
def _engine() -> Generator[_Engine]:
    """A server that records each request's encoding, which decides whether the Hatchet engine compresses its reply.

    Its own replies are never compressed, so that a client without the workaround can't fail on one.
    """

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            connection = h2.connection.H2Connection(h2.config.H2Configuration(client_side=False))
            connection.initiate_connection()
            self.request.sendall(connection.data_to_send())
            while data := self.request.recv(65535):
                for event in connection.receive_data(data):
                    if isinstance(event, h2.events.RequestReceived):
                        engine.request_encodings.append(dict(event.headers).get(b'grpc-encoding'))
                    elif isinstance(event, h2.events.StreamEnded):
                        connection.send_headers(
                            event.stream_id, [(':status', '200'), ('content-type', 'application/grpc')]
                        )
                        connection.send_data(event.stream_id, struct.pack('>BI', 0, len(b'reply')) + b'reply')
                        connection.send_headers(event.stream_id, [('grpc-status', '0')], end_stream=True)
                self.request.sendall(connection.data_to_send())

    with socketserver.ThreadingTCPServer(('127.0.0.1', 0), Handler) as server:
        server.daemon_threads = True
        engine = _Engine(f'127.0.0.1:{server.server_address[1]}')
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield engine
        finally:
            server.shutdown()
            thread.join(READINESS_WAIT_TIMEOUT)


def _call_engine(address: str) -> None:
    """Call the server once on a sync and once on a `grpc.aio` channel, each opened as the SDK opens them."""
    config = ClientConfig.model_construct(host_port=address, tls_config=ClientTLSConfig(strategy='none'))

    with new_conn(config, False) as channel:
        assert channel.unary_unary('/test/Call')(b'request', timeout=READINESS_WAIT_TIMEOUT) == b'reply'

    async def call() -> None:
        async with new_conn(config, True) as channel:
            assert await channel.unary_unary('/test/Call')(b'request', timeout=READINESS_WAIT_TIMEOUT) == b'reply'

    asyncio.run(call())


def test_the_sdk_compresses_its_requests() -> None:
    """Without the workaround, the SDK compresses its requests.

    Not a VCR test: it speaks gRPC to a local server, to read the request headers that HTTP recordings can't see.
    """
    with _engine() as engine:
        _call_engine(engine.address)

    assert engine.request_encodings == [b'gzip', b'gzip']


def test_requests_are_uncompressed_under_the_workaround() -> None:
    """Neither a sync nor a `grpc.aio` channel of the SDK sends a compressed request.

    Not a VCR test: it speaks gRPC to a local server, to read the request headers that HTTP recordings can't see.
    """
    with _engine() as engine, uncompressed_replies():
        _call_engine(engine.address)

    assert engine.request_encodings == [None, None]


def test_the_embedded_worker_fixture_sends_uncompressed_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The fixture the Hatchet test modules start their engine with applies the workaround while it's open.

    Not a VCR test: it speaks gRPC to a local server, to read the request headers that HTTP recordings can't see.
    """

    def start_nothing(*_: object) -> Generator[None]:
        yield

    # Stands in for starting the engine and the worker, which the workaround wraps.
    monkeypatch.setattr(hatchet_worker, '_embedded_hatchet_worker', start_nothing)
    with _engine() as engine, embedded_hatchet_worker(tmp_path_factory, lambda _: (None, [])):
        _call_engine(engine.address)

    assert engine.request_encodings == [None, None]


@pytest.mark.subprocess(reason="the worker's action listener is a spawned interpreter, which the patches must reach")
def test_the_spawned_action_listener_sends_uncompressed_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process the worker spawns for its action listener sends no compressed request either.

    Not a VCR test: it speaks gRPC to a local server, to read the request headers that HTTP recordings can't see.
    """
    monkeypatch.setattr(hatchet_sdk.worker.worker, 'worker_action_listener_process', _call_engine)
    with _engine() as engine, uncompressed_replies():
        listener = multiprocessing.get_context('spawn').Process(
            target=hatchet_sdk.worker.worker.worker_action_listener_process, args=(engine.address,)
        )
        listener.start()
        listener.join(READINESS_WAIT_TIMEOUT)
        assert listener.exitcode == 0

    assert engine.request_encodings == [None, None]

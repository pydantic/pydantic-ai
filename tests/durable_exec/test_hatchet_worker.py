"""The Hatchet test fixtures' own helpers."""

from __future__ import annotations

import logging

import pytest

from ..conftest import try_import

with try_import() as imports_successful:
    import grpc._common
    from google.protobuf import struct_pb2

    from .hatchet_worker import _reporting_undecodable_replies  # pyright: ignore[reportPrivateUsage]

pytestmark = pytest.mark.skipif(not imports_successful(), reason='hatchet-sdk not installed')


def test_an_undecodable_reply_is_logged_with_its_bytes(caplog: pytest.LogCaptureFixture) -> None:
    """A reply grpc can't decode still decodes to `None`, and its bytes are logged; a decodable one passes through.

    Not a VCR test: it calls grpc's own deserialization hook, which the fixture wraps, with bytes it can and can't
    parse, as no recorded exchange with the engine has produced a corrupt reply.
    """
    valid = struct_pb2.Value(string_value='ok').SerializeToString()
    with _reporting_undecodable_replies(), caplog.at_level(logging.ERROR):
        # Looked up inside, as grpc does at each call, to get the wrapped function.
        deserialize = grpc._common.deserialize  # pyright: ignore[reportPrivateUsage]
        assert deserialize(valid, struct_pb2.Value.FromString) == struct_pb2.Value(string_value='ok')
        assert deserialize(b'\x1f\x8b\xff', struct_pb2.Value.FromString) is None

    [record] = [record for record in caplog.records if record.name.endswith('hatchet_worker')]
    message = record.getMessage()
    assert message.startswith('Undecodable gRPC reply for ')
    assert '3 bytes, gzip magic True, head 1f8bff, tail 1f8bff' in message

"""The private pieces of the socket peer transport, and the in-memory behavior the transport must match."""

from __future__ import annotations

import os
import socket
import stat
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.peers import InMemoryPeerNetwork, LocalPeerInbox, PeerInfo, PeerMessage, PeerSender
from pydantic_ai_harness.peers._socket import (
    MAX_FRAME_BYTES,
    MAX_SOCKET_PATH_BYTES,
    RECORD,
    Error,
    Hello,
    HelloReply,
    Record,
    Send,
    SendReply,
    check_private_directory,
    check_socket_path,
    decode_frame,
    encode_frame,
    owned_socket,
    probe_record,
)
from pydantic_ai_harness.peers._types import PeerDelivery

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='Unix sockets and POSIX modes')


@pytest.fixture
def short_dir() -> Iterator[Path]:
    """A private directory with a path short enough for `sun_path`; `tmp_path` can exceed it."""
    with TemporaryDirectory(prefix='pp') as name:
        yield Path(name)


def message(text: str = 'hi') -> PeerMessage:
    return PeerMessage(
        id='m1',
        sender=PeerSender(id='s', handle='sender'),
        recipient='r',
        text=text,
        sent_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


class TestFrames:
    def test_every_frame_round_trips_as_one_line(self) -> None:
        delivery = PeerDelivery(message_id='m1', status='queued', pending=1)
        for frame in (
            Hello(),
            HelloReply(instance='i', info=PeerInfo(id='a', handle='alice')),
            Send(message=message()),
            SendReply(delivery=delivery),
            Error(error='refused', message='no'),
        ):
            line = encode_frame(frame)
            assert line.endswith(b'\n') and line.count(b'\n') == 1
            assert decode_frame(line) == frame

    def test_oversized_frame_is_rejected_both_ways(self) -> None:
        with pytest.raises(UserError, match='at most'):
            encode_frame(Send(message=message('x' * MAX_FRAME_BYTES)))
        assert decode_frame(b'x' * MAX_FRAME_BYTES + b'\n') is None

    @pytest.mark.parametrize(
        'line',
        [b'', b'{"op":"hello","protocol":1}', b'not json\n', b'{"op":"nope"}\n', b'{"op":"hello","protocol":2}\n'],
    )
    def test_unterminated_unknown_or_invalid_frame_decodes_to_none(self, line: bytes) -> None:
        assert decode_frame(line) is None


class TestPrivatePaths:
    def test_private_directory_is_accepted(self, short_dir: Path) -> None:
        short_dir.chmod(0o700)
        assert check_private_directory(short_dir) == short_dir

    @pytest.mark.parametrize('mode', [0o750, 0o705, 0o777])
    def test_group_or_world_access_is_refused(self, short_dir: Path, mode: int) -> None:
        short_dir.chmod(mode)
        with pytest.raises(UserError, match='0700'):
            check_private_directory(short_dir)

    def test_file_symlink_and_relative_path_are_refused(self, short_dir: Path) -> None:
        short_dir.chmod(0o700)
        file = short_dir / 'f'
        file.touch()
        link = short_dir / 'link'
        link.symlink_to(short_dir)
        for path in (file, link):
            with pytest.raises(UserError, match='0700'):
                check_private_directory(path)
        with pytest.raises(UserError, match='absolute'):
            check_private_directory(Path('relative'))

    def test_socket_path_length_limit(self) -> None:
        fits = Path('/' + 'a' * (MAX_SOCKET_PATH_BYTES - 1))
        assert check_socket_path(fits) == fits
        with pytest.raises(UserError, match='shorter'):
            check_socket_path(Path('/' + 'a' * MAX_SOCKET_PATH_BYTES))

    def test_owned_socket_requires_a_private_socket(self, short_dir: Path) -> None:
        path = short_dir / 's.sock'
        assert not owned_socket(path)
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(path))
            path.chmod(0o600)
            assert owned_socket(path)
            path.chmod(0o660)
            assert not owned_socket(path)
        regular = short_dir / 'regular'
        regular.touch(mode=0o600)
        assert not owned_socket(regular)


class TestStaleRecords:
    @staticmethod
    def register(directory: Path, *, instance: str = 'inst', mode: int = 0o600) -> tuple[Path, Path]:
        record = directory / 'a.json'
        record.write_bytes(RECORD.dump_json(Record(id='a', handle='alice', pid=os.getpid(), instance=instance)))
        record.chmod(mode)
        return record, directory / 'a.sock'

    @staticmethod
    def bind(path: Path) -> socket.socket:
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(path))
        path.chmod(0o600)
        return listener

    async def test_live_member_is_returned_untouched(self, short_dir: Path) -> None:
        record, path = self.register(short_dir)
        with self.bind(path):

            async def ping(_: Path) -> str:
                return 'inst'

            found = await probe_record(record, path, ping)
        assert found == Record(id='a', handle='alice', pid=os.getpid(), instance='inst')
        assert record.exists() and path.exists()

    async def test_refused_socket_removes_socket_and_record(self, short_dir: Path) -> None:
        record, path = self.register(short_dir)
        self.bind(path).close()

        async def ping(_: Path) -> str:
            raise ConnectionRefusedError

        assert await probe_record(record, path, ping) is None
        assert not record.exists() and not path.exists()

    async def test_reused_pid_removes_only_the_record(self, short_dir: Path) -> None:
        record, path = self.register(short_dir, instance='old')
        with self.bind(path):

            async def ping(_: Path) -> str:
                return 'new'

            assert await probe_record(record, path, ping) is None
        assert not record.exists() and path.exists()

    async def test_record_without_a_socket_is_removed(self, short_dir: Path) -> None:
        record, path = self.register(short_dir)

        async def ping(_: Path) -> str:
            raise AssertionError('no socket to ping')

        assert await probe_record(record, path, ping) is None
        assert not record.exists()

    async def test_slow_member_is_skipped_and_kept(self, short_dir: Path) -> None:
        record, path = self.register(short_dir)
        with self.bind(path):

            async def ping(_: Path) -> str:
                raise TimeoutError

            assert await probe_record(record, path, ping) is None
        assert record.exists() and path.exists()

    @pytest.mark.parametrize('mode', [0o640, 0o666])
    async def test_non_private_record_is_skipped_and_kept(self, short_dir: Path, mode: int) -> None:
        record, path = self.register(short_dir, mode=mode)

        async def ping(_: Path) -> str:
            raise AssertionError('never pinged')

        assert await probe_record(record, path, ping) is None
        assert record.exists()

    async def test_group_accessible_socket_is_never_pinged(self, short_dir: Path) -> None:
        record, path = self.register(short_dir)
        with self.bind(path):
            path.chmod(0o666)

            async def ping(_: Path) -> str:
                raise AssertionError('never pinged')

            assert await probe_record(record, path, ping) is None
        assert record.exists() and stat.S_IMODE(path.lstat().st_mode) == 0o666

    async def test_missing_or_invalid_record_is_skipped(self, short_dir: Path) -> None:
        async def ping(_: Path) -> str:
            raise AssertionError('never pinged')

        assert await probe_record(short_dir / 'none.json', short_dir / 'none.sock', ping) is None
        bad = short_dir / 'bad.json'
        bad.write_text('{}')
        bad.chmod(0o600)
        assert await probe_record(bad, short_dir / 'bad.sock', ping) is None


class TestInMemoryParity:
    """What `InMemoryPeerNetwork` does, which a socket network's connection must do the same."""

    async def test_queued_then_idempotent_then_full_then_too_long(self) -> None:
        inbox = LocalPeerInbox(max_pending=1, max_message_bytes=4)
        network = InMemoryPeerNetwork()
        network.join(handle='target', inbox=inbox)
        sender = network.join(handle='sender')
        target = (await sender.peers())[0]
        first = await sender.send(target.id, 'hi', key='a')
        assert first.status == 'queued' and first.pending == 1
        assert await sender.send(target.id, 'hi', key='a') == first
        too_long = await sender.send(target.id, 'hello', key='b')
        assert (too_long.status, too_long.reason) == ('refused', 'too long')
        full = await sender.send(target.id, 'yo', key='c')
        assert (full.status, full.reason, full.pending) == ('refused', 'inbox full', 1)

    async def test_send_to_an_unknown_id_raises_lookup_error(self) -> None:
        network = InMemoryPeerNetwork()
        sender = network.join(handle='sender')
        with pytest.raises(LookupError):
            await sender.send('nobody', 'hi', key='a')

    async def test_a_peer_that_refuses_messages_says_so(self) -> None:
        network = InMemoryPeerNetwork()
        network.join(handle='target')
        sender = network.join(handle='sender')
        target = (await sender.peers())[0]
        assert not target.accepts_messages
        assert (await sender.send(target.id, 'hi', key='a')).reason == 'does not accept messages'

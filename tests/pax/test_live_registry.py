"""Socket discovery uses real in-process Unix sockets and private files."""

import asyncio
import ctypes
import os
import socket
import stat
import struct
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

import pytest
from anyio import CancelScope, from_thread, to_thread
from pydantic import TypeAdapter

from pydantic_ai_pax.cli import cli
from pydantic_ai_pax.config.private_files import write_private
from pydantic_ai_pax.runtime import live_registry
from pydantic_ai_pax.runtime.live_registry import (
    ControlError,
    ControlProtocolError,
    Hello,
    HelloRequest,
    LiveEntry,
    LiveRecord,
    LiveRegistry,
    ResponseTooLargeError,
    listing,
    peer_uid,
    request,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT

_RECORD = TypeAdapter(LiveRecord)


def subscribe(callback: Callable[[], None]) -> Callable[[], None]:
    return lambda: None


@pytest.fixture
def private_runtime(runtime_directory: Path) -> Path:
    directory = runtime_directory / 'state' / 'live'
    directory.mkdir(parents=True, mode=0o700)
    return directory


async def save_record(directory: Path, record: LiveRecord) -> Path:
    path = directory / f'{record.pid}.json'
    await to_thread.run_sync(write_private, path, _RECORD.dump_json(record).decode())
    return path


async def test_control_lifecycle_and_bounded_frames(private_runtime: Path) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    async with registry.serving(subscribe):
        path = registry.socket_path
        assert path is not None
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.parent.stat().st_mode & 0o777 == 0o700
        record = private_runtime / f'{registry.pid}.json'
        assert record.stat().st_mode & 0o777 == 0o600
        assert set(TypeAdapter(dict[str, object]).validate_json(record.read_bytes())) == {'pid', 'instance', 'socket'}
        reply = await request(path, HelloRequest())
        assert reply.instance == registry.instance and reply.sessions == []
        assert reply.protocol == 1
        reader, writer = await asyncio.open_unix_connection(str(path))
        writer.write(b'x' * 70_000 + b'\n')
        await writer.drain()
        with suppress(ConnectionResetError):
            assert await asyncio.wait_for(reader.read(), READINESS_WAIT_TIMEOUT) == b''
        writer.close()
        with suppress(ConnectionResetError):
            await writer.wait_closed()
    assert not path.exists() and not record.exists()


async def test_nonreading_client_cannot_block_shutdown(private_runtime: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    sending = asyncio.Event()
    writers: list[asyncio.StreamWriter] = []

    def large_reply() -> Hello:
        # Expire only the write deadline, after the request was accepted, without a real timeout wait.
        monkeypatch.setattr(live_registry, '_TIMEOUT', 0)
        sending.set()
        return Hello(
            op='hello_reply',
            instance=registry.instance,
            sessions=[
                LiveEntry(
                    id='x',
                    name='folder',
                    conversation_id='x',
                    title='x' * 900_000,
                    workspace='x',
                    model='test',
                    status='idle',
                )
            ],
        )

    monkeypatch.setattr(registry, 'snapshot', large_reply)

    async def serve_once() -> None:
        async with registry.serving(subscribe):
            assert not sending.is_set(), 'status tracking must not eagerly build the metadata reply'
            assert registry.socket_path is not None
            _reader, writer = await asyncio.open_unix_connection(str(registry.socket_path))
            writers.append(writer)
            transport = writer.transport
            assert isinstance(transport, asyncio.Transport)
            transport.pause_reading()
            writer.write(b'{"op":"hello","protocol":1}\n')
            await writer.drain()
            await sending.wait()

    try:
        await asyncio.wait_for(serve_once(), READINESS_WAIT_TIMEOUT)
        assert registry.socket_path is not None and not registry.socket_path.exists()
    finally:
        for writer in writers:
            writer.close()
            with suppress(ConnectionResetError):
                await writer.wait_closed()


@pytest.mark.parametrize(
    'frame', [b'{\n', b'[]\n', b'{"op":"list"}\n', b'{"op":"unknown"}\n', b'{"op":"hello","protocol":2}\n']
)
async def test_invalid_or_unknown_frame_returns_typed_error(private_runtime: Path, frame: bytes) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    async with registry.serving(subscribe):
        assert registry.socket_path is not None
        reader, writer = await asyncio.open_unix_connection(str(registry.socket_path))
        writer.write(frame)
        await writer.drain()
        reply = TypeAdapter(ControlError).validate_json(await reader.readline())
        assert reply.error == 'unsupported'
        writer.close()
        await writer.wait_closed()


@pytest.mark.parametrize('cross_environment', [False, True])
async def test_listing_verifies_nonce_across_environments(
    private_runtime: Path, monkeypatch: pytest.MonkeyPatch, cross_environment: bool
) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    async with registry.serving(subscribe):
        path = registry.socket_path
        assert path is not None
        record_path = private_runtime / f'{registry.pid}.json'
        record = _RECORD.validate_json(record_path.read_bytes())
        if cross_environment:
            monkeypatch.setenv('XDG_RUNTIME_DIR', str(private_runtime / 'another-terminal'))
        result = await listing(directory=private_runtime)
        assert [(process.pid, process.instance, process.sessions) for process in result] == [
            (registry.pid, registry.instance, [])
        ]
        await save_record(private_runtime, replace(record, instance='reused-pid'))
        assert await listing(directory=private_runtime) == []
        assert not record_path.exists() and path.exists()


@pytest.mark.parametrize('size', [100_000, 1_100_000])
async def test_large_hello_is_bounded_and_oversize_is_visible(private_runtime: Path, size: int) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    async with registry.serving(subscribe):
        assert registry.socket_path is not None
        registry.snapshot = lambda: Hello(
            op='hello_reply',
            instance=registry.instance,
            protocol=1,
            sessions=[
                LiveEntry(
                    id='x',
                    name='folder',
                    conversation_id='x',
                    title='x' * size,
                    workspace='x',
                    model='test',
                    status='idle',
                )
            ],
        )
        if size > 1_048_576:
            with pytest.raises(ResponseTooLargeError, match='exceeds 1 MiB'):
                await request(registry.socket_path, HelloRequest())
            with pytest.raises(ResponseTooLargeError, match='exceeds 1 MiB'):
                await listing(directory=private_runtime)
        else:
            reply = await request(registry.socket_path, HelloRequest())
            assert len(reply.sessions[0].title) == size


@pytest.mark.parametrize(
    ('reply', 'error', 'message'),
    [
        (b'', ValueError, 'Invalid control frame'),
        (b'{}', ValueError, 'Invalid control frame'),
        (b'{}\n', ControlProtocolError, 'Invalid control frame'),
        (b'{"op":"hello","protocol":1}\n', ControlProtocolError, 'Unexpected hello reply'),
        (
            b'{"op":"send_reply","delivered":"started","status":"idle"}\n',
            ControlProtocolError,
            'Unexpected send_reply reply',
        ),
        (b'{"op":"error","error":"unsupported","message":"no"}\n', ControlProtocolError, 'no'),
    ],
)
async def test_client_rejects_invalid_replies(
    private_runtime: Path, reply: bytes, error: type[Exception], message: str
) -> None:
    async def respond(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readline()
        writer.write(reply)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    path = private_runtime / 'reply.sock'
    async with await asyncio.start_unix_server(respond, path=str(path)):
        with pytest.raises(error, match=message):
            await request(path, HelloRequest())


@pytest.mark.parametrize('result', [0, -1])
def test_darwin_peer_uid(monkeypatch: pytest.MonkeyPatch, result: int) -> None:
    class LibC:
        @staticmethod
        def getpeereid(fd: int, uid: ctypes.c_void_p, gid: ctypes.c_void_p) -> int:
            ctypes.cast(uid, ctypes.POINTER(ctypes.c_uint))[0] = os.getuid()
            return result

    def library(name: str | None, *, use_errno: bool) -> LibC:
        return LibC()

    monkeypatch.setattr(live_registry.sys, 'platform', 'darwin')
    monkeypatch.setattr(live_registry.ctypes, 'CDLL', library)
    with socket.socket() as connection:
        assert peer_uid(connection) == (os.getuid() if result == 0 else None)


@pytest.mark.parametrize('uid', [501, 4_294_967_294])
def test_linux_peer_uid(monkeypatch: pytest.MonkeyPatch, uid: int) -> None:
    def credentials(connection: socket.socket, level: int, option: int, size: int) -> bytes:
        assert (level, option, size) == (socket.SOL_SOCKET, 12345, 12)
        return struct.pack('iII', os.getpid(), uid, os.getgid())

    monkeypatch.setattr(live_registry.sys, 'platform', 'linux')
    monkeypatch.setattr(socket, 'SO_PEERCRED', 12345, raising=False)
    monkeypatch.setattr(socket.socket, 'getsockopt', credentials)
    with socket.socket() as connection:
        assert peer_uid(connection) == uid


def test_missing_peer_credentials_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_registry.sys, 'platform', 'linux')
    monkeypatch.delattr(socket, 'SO_PEERCRED', raising=False)
    with socket.socket() as connection:
        assert peer_uid(connection) is None


async def test_socket_rejects_wrong_uid(private_runtime: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def other_uid(connection: socket.socket) -> int:
        return os.getuid() + 1

    registry = LiveRegistry(lambda: [], directory=private_runtime)
    async with registry.serving(subscribe):
        assert registry.socket_path is not None
        monkeypatch.setattr(live_registry, 'peer_uid', other_uid)
        reader, writer = await asyncio.open_unix_connection(str(registry.socket_path))
        writer.write(b'{"op":"hello","protocol":1}\n')
        await writer.drain()
        with suppress(ConnectionResetError):
            assert await reader.read() == b''
        writer.close()
        with suppress(ConnectionResetError):
            await writer.wait_closed()


@pytest.mark.parametrize('outcome', ['timeout', 'permission', 'missing', 'invalid', 'malformed'])
async def test_unverified_records_preserve_live_sockets(
    private_runtime: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    async with registry.serving(subscribe):
        path = registry.socket_path
        assert path is not None
        record_path = private_runtime / f'{registry.pid}.json'
        record = _RECORD.validate_json(record_path.read_bytes())
        if outcome == 'timeout':

            async def timeout(path: Path, frame: HelloRequest) -> Hello:
                raise TimeoutError

            monkeypatch.setattr(live_registry, 'request', timeout)
        elif outcome == 'permission':

            def denied(pid: int, signal: int) -> None:
                raise PermissionError

            monkeypatch.setattr(live_registry.os, 'kill', denied)
        elif outcome == 'missing':
            path.unlink()
        elif outcome == 'invalid':
            await save_record(private_runtime, replace(record, socket=str(private_runtime / 'unrelated.sock')))
        else:
            await to_thread.run_sync(write_private, record_path, '{')
        assert await listing(directory=private_runtime) == []
        assert record_path.exists() == (outcome != 'missing')
        assert path.exists() == (outcome != 'missing')


async def test_cleanup_preserves_socket_replaced_during_probe(
    private_runtime: Path, runtime_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid() + 100_000_000
    folder = runtime_directory / f'pydantic-clai2-{os.getuid()}'
    folder.mkdir(mode=0o700)
    path = folder / f'{pid}.sock'
    with socket.socket(socket.AF_UNIX) as abandoned, socket.socket(socket.AF_UNIX) as replacement:
        abandoned.bind(str(path))
        path.chmod(0o600)
        record_path = await save_record(private_runtime, LiveRecord(pid=pid, instance='old', socket=str(path)))

        def replace_socket(path: Path) -> None:
            path.rename(path.with_suffix('.old'))
            replacement.bind(str(path))
            path.chmod(0o600)
            replacement.listen()

        async def replaced_during_probe(path: Path, frame: HelloRequest) -> Hello:
            await to_thread.run_sync(replace_socket, path)
            raise ConnectionRefusedError

        monkeypatch.setattr(live_registry, 'request', replaced_during_probe)
        assert await listing(directory=private_runtime) == []
        assert path.exists() and not record_path.exists()


async def test_abandoned_socket_and_dead_pid_are_cleaned(private_runtime: Path, runtime_directory: Path) -> None:
    pid = os.getpid() + 100_000_000
    folder = runtime_directory / f'pydantic-clai2-{os.getuid()}'
    folder.mkdir(mode=0o700)
    path = folder / f'{pid}.sock'
    with socket.socket(socket.AF_UNIX) as abandoned:
        abandoned.bind(str(path))
    path.chmod(0o600)
    record_path = await save_record(private_runtime, LiveRecord(pid=pid, instance='dead', socket=str(path)))
    assert await listing(directory=private_runtime) == []
    assert not path.exists() and not record_path.exists()


async def test_process_probes_overlap(private_runtime: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = LiveRegistry(lambda: [], directory=private_runtime)
    second = LiveRegistry(lambda: [], directory=private_runtime)
    second.pid = os.getppid()
    both_started = asyncio.Event()
    calls = 0
    original = request

    async def gated(path: Path, frame: HelloRequest) -> Hello:
        nonlocal calls
        calls += 1
        if calls == 2:
            both_started.set()
        await both_started.wait()
        return await original(path, frame)

    monkeypatch.setattr(live_registry, 'request', gated)
    async with first.serving(subscribe), second.serving(subscribe):
        processes = await asyncio.wait_for(listing(directory=private_runtime), READINESS_WAIT_TIMEOUT)
        assert {process.pid for process in processes} == {first.pid, second.pid}


async def test_multiple_oversized_processes_keep_a_visible_error(
    private_runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = LiveRegistry(lambda: [], directory=private_runtime)
    second = LiveRegistry(lambda: [], directory=private_runtime)
    second.pid = os.getppid()

    def oversized() -> Hello:
        return Hello(
            op='hello_reply',
            instance='oversized',
            sessions=[
                LiveEntry(
                    id='x',
                    name='folder',
                    conversation_id='x',
                    title='x' * 1_100_000,
                    workspace='x',
                    model='test',
                    status='idle',
                )
            ],
        )

    monkeypatch.setattr(first, 'snapshot', oversized)
    monkeypatch.setattr(second, 'snapshot', oversized)
    async with first.serving(subscribe), second.serving(subscribe):
        with pytest.raises(ResponseTooLargeError, match='exceeds 1 MiB'):
            await listing(directory=private_runtime)


async def test_second_owner_cannot_replace_live_socket(private_runtime: Path) -> None:
    first = LiveRegistry(lambda: [], directory=private_runtime)
    second = LiveRegistry(lambda: [], directory=private_runtime)
    async with first.serving(subscribe):
        with pytest.raises(OSError, match='already active'):
            async with second.serving(subscribe):
                pass
        assert first.socket_path is not None
        assert (await request(first.socket_path, HelloRequest())).instance == first.instance


@pytest.mark.parametrize('error', [ControlProtocolError('Invalid control frame'), ValueError('Invalid control frame')])
async def test_unrecognised_listener_counts_as_active(
    private_runtime: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """A listener that answers outside this protocol keeps its socket and fails startup with `OSError`."""
    first = LiveRegistry(lambda: [], directory=private_runtime)
    second = LiveRegistry(lambda: [], directory=private_runtime)

    async def answer(path: Path, frame: HelloRequest) -> Hello:
        raise error

    async with first.serving(subscribe):
        monkeypatch.setattr(live_registry, 'request', answer)
        with pytest.raises(OSError, match='already active'):
            async with second.serving(subscribe):
                pass
        assert first.socket_path is not None and first.socket_path.exists()


@pytest.mark.parametrize('variable', ['TMPDIR', 'XDG_RUNTIME_DIR'])
async def test_relative_runtime_environment_is_discoverable(
    private_runtime: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    monkeypatch.chdir(private_runtime.parent.parent)
    monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
    monkeypatch.setenv(variable, 'runtime')
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    async with registry.serving(subscribe):
        assert [process.instance for process in await listing(directory=private_runtime)] == [registry.instance]
        assert registry.socket_path is not None and registry.socket_path.is_absolute()


async def test_socket_directory_symlink_is_not_followed(private_runtime: Path, runtime_directory: Path) -> None:
    target = runtime_directory / 'private-target'
    target.mkdir(mode=0o700)
    (runtime_directory / f'pydantic-clai2-{os.getuid()}').symlink_to(target, target_is_directory=True)
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    with pytest.raises(PermissionError, match='Unsafe Pax directory'):
        async with registry.serving(subscribe):
            pass
    assert list(target.iterdir()) == []


async def test_failed_record_write_cleans_up_listener(private_runtime: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(path: Path, value: str, *, replace: bool = True) -> None:
        raise OSError('disk full')

    registry = LiveRegistry(lambda: [], directory=private_runtime)
    monkeypatch.setattr(live_registry, 'write_private', fail)
    with pytest.raises(OSError, match='disk full'):
        async with registry.serving(subscribe):
            pass
    assert registry.socket_path is not None and not registry.socket_path.exists()
    assert list(private_runtime.iterdir()) == []


async def test_failed_server_start_removes_socket(private_runtime: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail(*args: object, **kwargs: object) -> None:
        raise OSError('no server')

    registry = LiveRegistry(lambda: [], directory=private_runtime)
    monkeypatch.setattr(asyncio, 'start_unix_server', fail)
    with pytest.raises(OSError, match='no server'):
        async with registry.serving(subscribe):
            pass
    assert registry.socket_path is not None and not registry.socket_path.exists()
    assert list(private_runtime.iterdir()) == []


async def test_cancelled_start_removes_socket(private_runtime: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    socket_path = live_registry._socket_path  # pyright: ignore[reportPrivateUsage]

    def cancel_then_resolve(directory: Path, pid: int) -> tuple[Path, int | None]:
        from_thread.run_sync(scope.cancel)
        return socket_path(directory, pid)

    registry = LiveRegistry(lambda: [], directory=private_runtime)
    monkeypatch.setattr(live_registry, '_socket_path', cancel_then_resolve)
    with CancelScope() as scope:
        async with registry.serving(subscribe):
            pass
    assert scope.cancelled_caught
    assert registry.socket_path is not None and not registry.socket_path.exists()


def test_sessions_command_rejects_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(sys, 'argv', ['pax', 'sessions'])
    with pytest.raises(SystemExit, match='requires Unix sockets'):
        cli.run()


async def socket_folder(directory: Path) -> Path:
    """The folder Pax puts its sockets in, as a registry serving once finds it."""
    registry = LiveRegistry(lambda: [], directory=directory)
    async with registry.serving(subscribe):
        assert registry.socket_path is not None
        return registry.socket_path.parent


def bound(sock: socket.socket, path: Path) -> int:
    """Bind `sock` at `path` without listening, so connecting is refused; returns the socket's inode."""
    sock.bind(str(path))
    path.chmod(0o600)
    return path.lstat().st_ino


async def test_an_oversized_request_is_refused_before_connecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live_registry, '_MAX_REQUEST', 1)
    with pytest.raises(ValueError, match='exceeds 64 KiB'):
        await request(tmp_path / 'none.sock', HelloRequest())


async def test_records_pax_did_not_write_are_skipped_and_kept(private_runtime: Path, tmp_path: Path) -> None:
    folder = await socket_folder(private_runtime)
    pid, parent = os.getpid(), os.getppid()
    shared = await save_record(private_runtime, LiveRecord(pid=pid, instance='a', socket=str(folder / f'{pid}.sock')))
    shared.chmod(0o644)
    renamed = private_runtime / '1.json'
    await to_thread.run_sync(
        write_private, renamed, _RECORD.dump_json(LiveRecord(pid=pid, instance='b', socket='')).decode()
    )
    # Its socket is a plain file, not one Pax made, so the record is left for whoever made it.
    (folder / f'{parent}.sock').write_text('')
    plain = await save_record(
        private_runtime, LiveRecord(pid=parent, instance='c', socket=str(folder / f'{parent}.sock'))
    )
    assert await listing(directory=private_runtime) == []
    assert shared.exists() and renamed.exists() and plain.exists()
    assert await listing(directory=tmp_path / 'missing') == []


async def test_a_live_process_refusing_its_socket_loses_its_record(private_runtime: Path) -> None:
    """A Pax that reused a dead one's PID and has not started listening keeps the socket it just bound."""
    pid = os.getpid()
    path = await socket_folder(private_runtime) / f'{pid}.sock'
    record = await save_record(private_runtime, LiveRecord(pid=pid, instance='a', socket=str(path)))

    def predate(path: Path) -> None:
        earlier = path.stat().st_mtime - 60
        os.utime(path, (earlier, earlier))

    await to_thread.run_sync(predate, record)
    with socket.socket(socket.AF_UNIX) as sock:
        bound(sock, path)
        assert await listing(directory=private_runtime) == []
        assert not record.exists() and path.exists()


async def test_an_oversized_reply_from_a_dead_process_is_visible(
    private_runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid() + 100_000_000
    path = await socket_folder(private_runtime) / f'{pid}.sock'

    async def oversized(path: Path, frame: HelloRequest) -> Hello:
        raise ResponseTooLargeError('Reply exceeds 1 MiB')

    monkeypatch.setattr(live_registry, 'request', oversized)
    with socket.socket(socket.AF_UNIX) as sock:
        bound(sock, path)
        await save_record(private_runtime, LiveRecord(pid=pid, instance='a', socket=str(path)))
        with pytest.raises(ResponseTooLargeError):
            await listing(directory=private_runtime)


async def test_unsafe_socket_paths_are_refused(
    private_runtime: Path, runtime_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    (await socket_folder(private_runtime) / f'{registry.pid}.sock').write_text('')
    with pytest.raises(PermissionError, match='Unsafe Pax socket'):
        async with registry.serving(subscribe):
            pass
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(runtime_directory / ('x' * 100)))
    with pytest.raises(OSError, match='too long'):
        async with registry.serving(subscribe):
            pass


async def test_an_abandoned_socket_swapped_before_cleanup_is_left(
    private_runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    path = await socket_folder(private_runtime) / f'{registry.pid}.sock'

    async def swapped(path: Path, frame: HelloRequest) -> Hello:
        await to_thread.run_sync(path.unlink)
        await to_thread.run_sync(path.write_text, '')
        raise ConnectionRefusedError

    monkeypatch.setattr(live_registry, 'request', swapped)
    with socket.socket(socket.AF_UNIX) as sock:
        bound(sock, path)
        with pytest.raises(OSError, match='changed during cleanup'):
            async with registry.serving(subscribe):
                pass
    assert path.exists()


async def test_a_record_another_instance_wrote_is_left_on_exit(private_runtime: Path) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    record = private_runtime / f'{registry.pid}.json'
    async with registry.serving(subscribe):
        await save_record(private_runtime, LiveRecord(pid=registry.pid, instance='other', socket=''))
    assert record.exists()


async def test_an_abandoned_socket_is_replaced_and_a_partial_frame_ignored(private_runtime: Path) -> None:
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    path = await socket_folder(private_runtime) / f'{registry.pid}.sock'
    with socket.socket(socket.AF_UNIX) as sock:
        abandoned = bound(sock, path)
        async with registry.serving(subscribe):
            assert path.lstat().st_ino != abandoned
            reader, writer = await asyncio.open_unix_connection(str(path))
            writer.write(b'{')
            writer.write_eof()
            with suppress(ConnectionResetError):
                assert await asyncio.wait_for(reader.read(), READINESS_WAIT_TIMEOUT) == b''
            writer.close()
            with suppress(ConnectionResetError):
                await writer.wait_closed()


async def test_a_failed_bind_closes_the_listener(private_runtime: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(mask: int) -> int:
        raise OSError('no umask')

    monkeypatch.setattr(live_registry.os, 'umask', refused)
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    with pytest.raises(OSError, match='no umask'):
        async with registry.serving(subscribe):
            pass
    assert registry.socket_path is not None and not registry.socket_path.exists()


async def test_a_reused_pid_removes_the_refused_socket_with_its_record(private_runtime: Path) -> None:
    """A live process that reused a dead Pax's PID leaves neither its record nor its socket behind."""
    pid = os.getppid()
    path = await socket_folder(private_runtime) / f'{pid}.sock'
    with socket.socket(socket.AF_UNIX) as sock:
        bound(sock, path)
        record_path = await save_record(private_runtime, LiveRecord(pid=pid, instance='dead', socket=str(path)))
        assert await listing(directory=private_runtime) == []
        assert not record_path.exists() and not path.exists()


async def test_a_failed_lstat_after_bind_leaves_no_socket(
    private_runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: local Unix socket lifecycle, with no model request."""
    folder = await socket_folder(private_runtime)
    lstat = Path.lstat

    def fails_on_a_socket(path: Path) -> os.stat_result:
        info = lstat(path)
        if stat.S_ISSOCK(info.st_mode):
            raise OSError('lstat failed')
        return info

    monkeypatch.setattr(live_registry.Path, 'lstat', fails_on_a_socket)
    registry = LiveRegistry(lambda: [], directory=private_runtime)
    with pytest.raises(OSError, match='lstat failed'):
        async with registry.serving(subscribe):
            pass
    assert not [path for path in folder.iterdir() if path.name.startswith(f'{registry.pid}.')]

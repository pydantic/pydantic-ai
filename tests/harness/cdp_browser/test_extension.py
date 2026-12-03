"""Tests for the Pydantic AI Browser Control extension's installer and its relay.

The relay is the program the browser starts, so it is driven the way the browser drives it: `main()` with pipes
for stdin and stdout, and real websocket clients. Only the browser and the extension are stood in for. What a real
browser does with them is checked by `scripts/cdp_browser_extension_smoke.py`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import anyio
import anyio.to_thread
import pytest
from anyio.abc import SocketStream
from inline_snapshot import snapshot
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidMessage, InvalidStatus

from pydantic_ai_harness.cdp_browser import _cdp_relay as relay_module
from pydantic_ai_harness.cdp_browser.__main__ import main as cli
from tests._timeouts import READINESS_WAIT_TIMEOUT

EXTENSION_ORIGIN = 'chrome-extension://jmdancchibndblndoaimmgfdgodpjood/'
REPOSITORY = Path(__file__).parents[3]


@dataclass
class Checks:
    """Stands in for `subprocess.run`, so installing starts no interpreter."""

    commands: list[list[str]]
    check_status: int = 0
    uv_status: int = 0
    wrapper_missing: bool = False

    def run(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if command[-1] == '--check':
            if self.wrapper_missing:
                raise FileNotFoundError(command[0])
            return subprocess.CompletedProcess(command, self.check_status)
        return subprocess.CompletedProcess(command, self.uv_status, stdout='/found/python\n')


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch) -> Checks:
    checks = Checks(commands=[])
    monkeypatch.setattr(subprocess, 'run', checks.run)
    monkeypatch.setenv('UV', '/fake/uv')
    return checks


def test_the_manifest_key_gives_the_extension_id():
    """The relay's manifest allows `EXTENSION_ORIGIN` only, so the extension's key has to produce that id."""
    manifest = json.loads((REPOSITORY / 'browser-extension' / 'manifest.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256(base64.b64decode(manifest['key'])).hexdigest()[:32]
    assert ''.join(chr(ord('a') + int(c, 16)) for c in digest) == EXTENSION_ORIGIN.split('/')[2]


class TestInstallRelay:
    def test_install_then_uninstall(
        self, state_dir: Path, tmp_path: Path, checks: Checks, capsys: pytest.CaptureFixture[str]
    ):
        profile = tmp_path / 'profile'
        assert cli(['install-relay', '--browser-dir', str(profile)]) == 0
        wrapper = state_dir / 'cdp-relay.sh'
        assert checks.commands == [
            ['/fake/uv', 'python', 'find', '--no-project', '>=3.11+gil'],
            [str(state_dir / 'cdp-relay.new.sh'), '--check'],
        ]
        assert wrapper.read_text().endswith(
            f'exec /found/python -S {shlex.quote(str(state_dir / "cdp_relay.py"))} "$@"\n'
        )
        assert os.access(wrapper, os.X_OK)
        assert (state_dir / 'cdp_relay.py').read_text() == Path(relay_module.__file__).read_text(encoding='utf-8')
        manifest = json.loads((profile / 'NativeMessagingHosts' / 'dev.pydantic.browser_cdp.json').read_text())
        assert manifest == {
            'name': 'dev.pydantic.browser_cdp',
            'description': 'Pydantic AI Browser Control CDP relay',
            'path': str(wrapper),
            'type': 'stdio',
            'allowed_origins': [EXTENSION_ORIGIN],
        }
        assert capsys.readouterr().out == snapshot(f"""\
Relay installed. Wrote:

  {state_dir / 'cdp_relay.py'}
  {wrapper}
  {profile / 'NativeMessagingHosts' / 'dev.pydantic.browser_cdp.json'}

Install the Pydantic AI Browser Control extension in the browser if it is not there yet,
then click the extension's toolbar button to check that it is connected.
""")

        # Installing again writes the wrapper again, with the Python named.
        assert cli(['install-relay', '--browser-dir', str(profile), '--python', '/a $HOME/python']) == 0
        assert "exec '/a $HOME/python' -S" in wrapper.read_text()
        # The browser starts the wrapper from another directory, so a relative path is made absolute.
        assert cli(['install-relay', '--browser-dir', str(profile), '--python', 'bin/python']) == 0
        assert f'exec {shlex.quote(str(Path("bin/python").absolute()))} -S' in wrapper.read_text()

        capsys.readouterr()
        assert cli(['uninstall-relay', '--browser-dir', str(profile)]) == 0
        assert not (profile / 'NativeMessagingHosts' / 'dev.pydantic.browser_cdp.json').exists()
        # Removing one browser's registration keeps the relay for the others.
        assert sorted(path.name for path in state_dir.iterdir()) == ['cdp-relay.sh', 'cdp_relay.py']
        assert capsys.readouterr().out == snapshot(f"""\
Relay uninstalled. Removed:

  {profile / 'NativeMessagingHosts' / 'dev.pydantic.browser_cdp.json'}

Remove the extension itself at chrome://extensions.
""")
        assert cli(['uninstall-relay', '--browser-dir', str(profile)]) == 0
        assert capsys.readouterr().out == snapshot("""\
Nothing to remove.

Remove the extension itself at chrome://extensions.
""")

    @pytest.mark.parametrize(
        ('platform', 'browser'), [('darwin', 'Library/Application Support/Google/Chrome'), ('linux', 'cfg/chromium')]
    )
    def test_registers_with_the_browsers_found(
        self,
        state_dir: Path,
        tmp_path: Path,
        checks: Checks,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        platform: str,
        browser: str,
    ):
        monkeypatch.setattr(sys, 'platform', platform)
        monkeypatch.setattr(Path, 'home', lambda: tmp_path)
        monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'cfg'))
        assert cli(['install-relay']) == 1
        assert capsys.readouterr().err == snapshot(
            'Not installed: No Chromium browser found. Name one with --browser, or its directory with --browser-dir.\n'
        )
        (tmp_path / browser).mkdir(parents=True)
        assert cli(['install-relay']) == 0
        registered = tmp_path / browser / 'NativeMessagingHosts' / 'dev.pydantic.browser_cdp.json'
        assert registered.is_file()
        assert cli(['uninstall-relay']) == 0
        assert not registered.exists()
        assert sorted(path.name for path in state_dir.iterdir()) == []

    def test_registers_with_the_browser_named(
        self,
        state_dir: Path,
        tmp_path: Path,
        checks: Checks,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ):
        monkeypatch.setattr(sys, 'platform', 'linux')
        monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'cfg'))
        (tmp_path / 'cfg' / 'chromium').mkdir(parents=True)
        # Only the browser named, whether or not it has run yet, and not the one found.
        assert cli(['install-relay', '--browser', 'brave']) == 0
        registered = tmp_path / 'cfg/BraveSoftware/Brave-Browser/NativeMessagingHosts/dev.pydantic.browser_cdp.json'
        assert registered.is_file()
        assert not (tmp_path / 'cfg/chromium/NativeMessagingHosts').exists()
        assert cli(['uninstall-relay', '--browser', 'brave']) == 0
        assert not registered.exists()

        capsys.readouterr()
        assert cli(['install-relay', '--browser', 'arc']) == 1
        assert cli(['uninstall-relay', '--browser', 'arc']) == 1
        assert capsys.readouterr().err == snapshot("""\
Not installed: arc is not known on this platform. Known: chrome, chrome-beta, chrome-dev, chromium, edge, brave, vivaldi.
Not uninstalled: arc is not known on this platform. Known: chrome, chrome-beta, chrome-dev, chromium, edge, brave, vivaldi.
""")

    @pytest.mark.parametrize('failure', ['check_status', 'wrapper_missing'])
    def test_a_python_that_cannot_run_the_relay(
        self, state_dir: Path, tmp_path: Path, checks: Checks, capsys: pytest.CaptureFixture[str], failure: str
    ):
        setattr(checks, failure, 1)
        assert cli(['install-relay', '--browser-dir', str(tmp_path / 'profile'), '--python', 'no-such-python']) == 1
        assert capsys.readouterr().err == snapshot(
            'Not installed: no-such-python could not run the relay. Choose a Python 3.11 or later with --python.\n'
        )
        assert not (tmp_path / 'profile').exists()
        assert sorted(path.name for path in state_dir.iterdir()) == ['cdp_relay.py']

    def test_a_failed_reinstall_keeps_the_wrapper_that_works(self, state_dir: Path, tmp_path: Path, checks: Checks):
        profile = str(tmp_path / 'profile')
        assert cli(['install-relay', '--browser-dir', profile, '--python', '/good/python']) == 0
        checks.check_status = 1
        assert cli(['install-relay', '--browser-dir', profile, '--python', '/bad/python']) == 1
        assert 'exec /good/python -S' in (state_dir / 'cdp-relay.sh').read_text()
        assert sorted(path.name for path in state_dir.iterdir()) == ['cdp-relay.sh', 'cdp_relay.py']

    def test_a_browser_directory_under_a_file(
        self, state_dir: Path, tmp_path: Path, checks: Checks, capsys: pytest.CaptureFixture[str]
    ):
        (tmp_path / 'file').write_text('')
        assert cli(['install-relay', '--browser-dir', str(tmp_path / 'file' / 'profile')]) == 1
        assert capsys.readouterr().err.startswith('Not installed: [Errno ')

    @pytest.mark.parametrize('uv', ['fails', 'missing'])
    def test_without_uv_the_base_interpreter_runs_the_relay(
        self, state_dir: Path, tmp_path: Path, checks: Checks, monkeypatch: pytest.MonkeyPatch, uv: str
    ):
        checks.uv_status = 1
        if uv == 'missing':
            monkeypatch.delenv('UV')

            def no_uv(name: str) -> None:
                return None

            monkeypatch.setattr(shutil, 'which', no_uv)
        assert cli(['install-relay', '--browser-dir', str(tmp_path / 'profile')]) == 0
        assert f'exec {shlex.quote(getattr(sys, "_base_executable"))} -S' in (state_dir / 'cdp-relay.sh').read_text()


@pytest.fixture
def blockbuster_excluded_modules() -> tuple[str, ...]:
    """The relay is a program of its own with an event loop to itself, which it blocks to log and to write to Chrome."""
    return ('pydantic_ai_harness.cdp_browser._cdp_relay',)


def write_message(pipe: BinaryIO, message: object) -> None:
    data = json.dumps(message).encode()
    pipe.write(struct.pack('=I', len(data)) + data)
    pipe.flush()


def read_message(pipe: BinaryIO) -> dict[str, object]:
    (length,) = struct.unpack('=I', pipe.read(4))
    return json.loads(pipe.read(length))


@dataclass(eq=False)
class StandardStream:
    """Stands in for `sys.stdin` or `sys.stdout`, of which the relay uses only the binary stream."""

    buffer: BinaryIO


@dataclass
class Relay:
    """The browser's end of a running relay: the pipes it reads and writes, and where clients connect."""

    to_relay: BinaryIO
    from_relay: BinaryIO
    state_dir: Path
    url: str = ''

    def send(self, message: object) -> None:
        write_message(self.to_relay, message)

    async def receive(self) -> dict[str, object]:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            return await anyio.to_thread.run_sync(read_message, self.from_relay, abandon_on_cancel=True)

    def address_files(self) -> list[Path]:
        return list((self.state_dir / 'hosts').glob('*.json'))


@pytest.fixture
async def relay(state_dir: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[Relay]:
    """The relay's `main()`, running in a thread as the browser's native messaging host until its stdin closes."""
    stdin_read, stdin_write = os.pipe()
    stdout_read, stdout_write = os.pipe()
    relay_stdin, relay_stdout = os.fdopen(stdin_read, 'rb'), os.fdopen(stdout_write, 'wb')
    monkeypatch.setattr(sys, 'stdin', StandardStream(relay_stdin))
    monkeypatch.setattr(sys, 'stdout', StandardStream(relay_stdout))
    monkeypatch.setattr(sys, 'argv', ['cdp_relay.py', EXTENSION_ORIGIN])
    running = Relay(os.fdopen(stdin_write, 'wb'), os.fdopen(stdout_read, 'rb'), state_dir)
    async with anyio.create_task_group() as tg:
        tg.start_soon(anyio.to_thread.run_sync, relay_module.main)
        try:
            running.send({'type': 'hello', 'version': '0.1.0'})
            assert await running.receive() == {'type': 'welcome'}
            (address,) = running.address_files()
            host = json.loads(address.read_text())
            running.url = f'ws://127.0.0.1:{host["port"]}/{host["token"]}'
            yield running
        finally:
            # Closing its stdin is what stops the relay, so a failed test does not leave its thread running.
            running.to_relay.close()
    # `main()` has returned: the browser closing the pipe is what stops the relay.
    assert running.address_files() == []
    for pipe in (relay_stdin, relay_stdout, running.from_relay):
        pipe.close()


def frame(opcode: int, payload: bytes = b'', *, final: bool = True, masked: bool = True) -> bytes:
    """One WebSocket frame, as a client sends it."""
    header = bytes([(0x80 if final else 0) | opcode, (0x80 if masked else 0) | len(payload)])
    if not masked:
        return header + payload
    mask = b'\x01\x02\x03\x04'
    return header + mask + bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))


async def raw_client(relay: Relay, request: str | None = None) -> tuple[SocketStream, bytes]:
    """Connect without a WebSocket library, and return the stream and the relay's answer to the HTTP request."""
    port, path = relay.url.removeprefix('ws://127.0.0.1:').split('/')
    stream = await anyio.connect_tcp('127.0.0.1', int(port))
    await stream.send((request or f'GET /{path} HTTP/1.1\r\nSec-WebSocket-Key: a2V5\r\n\r\n').encode())
    return stream, await stream.receive()


async def receive_exactly(stream: SocketStream, size: int) -> bytes:
    data = b''
    while len(data) < size:
        data += await stream.receive(size - len(data))
    return data


class TestRelay:
    async def test_relays_commands_and_answers(self, relay: Relay, monkeypatch: pytest.MonkeyPatch):
        async with connect(relay.url) as client:
            assert await relay.receive() == {'type': 'open', 'client': 1}
            await client.send('{"id":1}')
            assert await relay.receive() == {'type': 'cdp', 'client': 1, 'message': {'id': 1}}
            # Each way, at each of the three lengths a frame header can state.
            medium = 'm' * 300
            await client.send(json.dumps({'id': 5, 'method': medium}))
            assert await relay.receive() == {'type': 'cdp', 'client': 1, 'message': {'id': 5, 'method': medium}}
            relay.send({'type': 'cdp', 'client': 1, 'message': {'id': 5, 'result': {'data': medium}}})
            assert json.loads(await client.recv()) == {'id': 5, 'result': {'data': medium}}
            long = 'x' * 70_000
            await client.send(json.dumps({'id': 2, 'method': long}))
            assert await relay.receive() == {'type': 'cdp', 'client': 1, 'message': {'id': 2, 'method': long}}
            relay.send({'type': 'cdp', 'client': 1, 'message': {'id': 2, 'result': {'data': long}}})
            assert json.loads(await client.recv()) == {'id': 2, 'result': {'data': long}}
            # A message for a client that has gone, or of a type the relay does not know, is dropped.
            relay.send({'type': 'cdp', 'client': 9, 'message': {'id': 3}})
            relay.send({'type': 'unknown'})
            relay.send({'type': 'cdp', 'client': 1, 'message': 'not an object'})
            assert json.loads(await client.recv()) == {}
            await (await client.ping())

            monkeypatch.setattr(relay_module, 'MAX_TO_CHROME', 100)
            await client.send(json.dumps({'id': 4, 'method': 'y' * 100}))
            assert json.loads(await client.recv()) == snapshot(
                {
                    'id': 4,
                    'error': {
                        'code': -32000,
                        'message': 'the command is larger than Chrome accepts from an extension (1 MB)',
                    },
                }
            )
            await client.send(json.dumps(['z' * 100]))
            assert json.loads(await client.recv())['id'] is None
        assert await relay.receive() == {'type': 'close', 'client': 1}
        log = (relay.state_dir / 'cdp-relay.log').read_text()
        assert f'started by {EXTENSION_ORIGIN}' in log and 'extension 0.1.0 connected' in log

    async def test_refuses_what_is_not_a_client(self, relay: Relay):
        with pytest.raises(InvalidStatus, match='403'):
            await connect(relay.url + 'x')
        # Every web page's request carries an `Origin`, and no CDP client's does.
        with pytest.raises(InvalidStatus, match='403'):
            await connect(relay.url, origin='https://example.com')  # pyright: ignore[reportArgumentType]
        with pytest.raises((InvalidMessage, OSError)):
            await connect(relay.url, additional_headers={'X-Long': 'x' * relay_module.MAX_REQUEST})
        token = relay.url.rsplit('/', 1)[1]
        for request in (f'POST /{token} HTTP/1.1\r\nSec-WebSocket-Key: a2V5\r\n\r\n', f'GET /{token} HTTP/1.1\r\n\r\n'):
            stream, answer = await raw_client(relay, request)
            assert answer.startswith(b'HTTP/1.1 403 Forbidden')
            await stream.aclose()

    async def test_websocket_frames(self, relay: Relay, monkeypatch: pytest.MonkeyPatch):
        stream, answer = await raw_client(relay)
        assert answer.startswith(b'HTTP/1.1 101 Switching Protocols')
        assert b'Sec-WebSocket-Accept: acoMowsaMs4gzl5sy2uaF1804GA=' in answer
        assert await relay.receive() == {'type': 'open', 'client': 1}
        # A message in two fragments, around an empty pong, which is ignored.
        await stream.send(frame(0x1, b'{"id":', final=False) + frame(0xA) + frame(0x0, b'7}'))
        assert await relay.receive() == {'type': 'cdp', 'client': 1, 'message': {'id': 7}}
        await stream.send(frame(0x9, b'hi'))
        assert await stream.receive() == b'\x8a\x02hi'
        # Pings do not count toward the size of a message.
        monkeypatch.setattr(relay_module, 'MAX_FROM_CHROME', 10)
        await stream.send(frame(0x9, b'123456') * 2)
        assert await receive_exactly(stream, 16) == b'\x8a\x06123456' * 2
        # A client must mask what it sends: the relay closes with a protocol error.
        await stream.send(frame(0x1, b'{}', masked=False))
        assert await stream.receive() == b'\x88\x02' + struct.pack('!H', 1002)
        await stream.aclose()
        assert await relay.receive() == {'type': 'close', 'client': 1}

        async with connect(relay.url) as client:
            assert await relay.receive() == {'type': 'open', 'client': 2}
            await client.send('{"id": 123456789}')
            with pytest.raises(ConnectionClosed) as closed:
                await client.recv()
            assert closed.value.rcvd is not None and closed.value.rcvd.code == 1009
        assert await relay.receive() == {'type': 'close', 'client': 2}

    async def test_stops_when_the_browser_sends_what_is_not_a_message(self, relay: Relay):
        async with connect(relay.url) as client:
            assert await relay.receive() == {'type': 'open', 'client': 1}
            relay.send(['not', 'an', 'object'])
            # The relay stops as it does when the browser closes the pipe, which ends its clients' connections.
            with pytest.raises(ConnectionClosed):
                await client.recv()

    def test_check_only_shows_the_python_runs_it(self, state_dir: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(sys, 'argv', ['cdp_relay.py', '--check'])
        relay_module.main()
        assert not state_dir.exists()

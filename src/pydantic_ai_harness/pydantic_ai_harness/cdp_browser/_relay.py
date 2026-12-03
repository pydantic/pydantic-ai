"""A CDP WebSocket endpoint relaying to the Pydantic AI Browser Control extension: its native messaging host.

`python -m pydantic_ai_harness.cdp_browser install-extension` copies this file out of the package and registers it
with the browser, which then starts it, with a plain Python and no packages, when the extension calls
`connectNative`. So it imports only the standard library, and nothing from this package. It runs until the browser
closes the pipe.

The browser talks to it on stdin and stdout: each message is JSON preceded by its length, a 4-byte integer in native
byte order. Nothing else may be written to stdout, so logs go to `cdp-relay.log` in the state directory.

Clients (`CDPBrowser(extension=True)`) connect to `ws://127.0.0.1:<port>/<token>` and speak CDP as they would to
Chrome itself; the extension's `service-worker.js` says which commands it emulates. The port and token are written
to `hosts/<pid>.json` in the state directory, readable only by the user, once the extension has said hello. A
connection with an `Origin` header is refused, as every web page's has one and no CDP client's does.

The WebSocket server implements what CDP clients use: text and binary messages, fragments, ping and close, but no
extensions such as compression.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import itertools
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path
from typing import BinaryIO, TypeGuard

MAX_TO_CHROME = 1024 * 1024
"""Chrome refuses a message from the relay larger than this."""

MAX_FROM_CHROME = 64 * 1024 * 1024
"""The largest message Chrome sends, and the largest accepted from a client."""

MAX_REQUEST = 16 * 1024
"""The longest HTTP request accepted when a client connects."""

WEBSOCKET_GUID = b'258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
"""Fixed by RFC 6455: the server returns the base64 SHA-1 of the client's `Sec-WebSocket-Key` followed by this."""

REFUSAL = b'HTTP/1.1 403 Forbidden\r\nContent-Length: 10\r\nConnection: close\r\n\r\nForbidden\n'


def main() -> None:
    """Run the relay until Chrome closes the pipe; with `--check`, only exit, to show this Python can run it."""
    if '--check' in sys.argv:
        return
    if sys.platform == 'win32':  # pragma: no cover
        import msvcrt

        # Otherwise Windows turns each \n written into \r\n, corrupting the length-prefixed messages.
        msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
        msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
    state_dir().mkdir(mode=0o700, parents=True, exist_ok=True)
    # Chrome passes the calling extension's origin.
    log(f'started by {" ".join(sys.argv[1:])} on Python {sys.version.split()[0]}')
    asyncio.run(serve(sys.stdin.buffer, sys.stdout.buffer))


async def serve(stdin: BinaryIO, stdout: BinaryIO) -> None:
    """Serve clients on a random local port, relaying their messages to and from the extension."""
    chrome = Chrome(asyncio.get_running_loop(), stdin, stdout)
    token = base64.urlsafe_b64encode(os.urandom(32)).rstrip(b'=').decode()
    clients: dict[object, WebSocket] = {}
    numbers = itertools.count(1)

    async def client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Relay one client's connection, from the HTTP upgrade until either side closes it."""
        try:
            ws = await upgrade(reader, writer, token)
            number = next(numbers)
            clients[number] = ws
            try:
                await relay_client(ws, number, chrome)
            finally:
                del clients[number]
        except (EOFError, OSError, ValueError):
            # Refused, closed for a protocol error, or disconnected (asyncio's IncompleteReadError is an EOFError).
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(client, '127.0.0.1', 0, limit=MAX_REQUEST)
    port: int = server.sockets[0].getsockname()[1]
    log(f'listening on 127.0.0.1:{port}')
    address = state_dir() / 'hosts' / f'{os.getpid()}.json'
    try:
        while (message := await chrome.messages.get()) is not None:
            if message.get('type') == 'hello':
                write_private(address, {'port': port, 'token': token, 'pid': os.getpid(), 'started': time.time()})
                chrome.send({'type': 'welcome'})
                log(f'extension {message.get("version")} connected')
            elif message.get('type') == 'cdp' and (ws := clients.get(message.get('client'))):
                await answer_client(ws, message.get('message'))
    finally:
        address.unlink(missing_ok=True)
        server.close()
        log('Chrome closed the pipe')


async def relay_client(ws: WebSocket, number: int, chrome: Chrome) -> None:
    """Pass a client's commands to the extension until the client disconnects, which raises."""
    chrome.send({'type': 'open', 'client': number})
    log(f'client {number} connected')
    try:
        while True:
            message: object = json.loads(await ws.receive())
            if not chrome.send({'type': 'cdp', 'client': number, 'message': message}):
                text = 'the command is larger than Chrome accepts from an extension (1 MB)'
                command_id = message.get('id') if is_object(message) else None
                await ws.send({'id': command_id, 'error': {'code': -32000, 'message': text}})
    finally:
        chrome.send({'type': 'close', 'client': number})
        log(f'client {number} disconnected')


async def answer_client(ws: WebSocket, message: object) -> None:
    """Send a client what the extension answered, or one of the tab's events."""
    try:
        await ws.send(message if is_object(message) else {})
    except OSError:  # pragma: no cover
        pass  # the client has gone; its own task reports it


def state_dir() -> Path:
    """Where the relay is installed, and where it writes its address and log."""
    if sys.platform == 'win32':  # pragma: no cover
        return Path(os.environ['LOCALAPPDATA']) / 'browser-agent'
    return Path(os.environ.get('XDG_STATE_HOME') or Path.home() / '.local/state') / 'browser-agent'


def is_object(value: object) -> TypeGuard[dict[str, object]]:
    """Whether `value` is a JSON object."""
    return isinstance(value, dict)


class Chrome:
    """The pipe to the extension. Reads run in a thread, as asyncio can't read a pipe on Windows."""

    def __init__(self, loop: asyncio.AbstractEventLoop, stdin: BinaryIO, stdout: BinaryIO):
        """Start the thread reading Chrome's messages into `messages`, which gets None when the pipe closes."""
        # The relay runs on the standard library alone, so it has no anyio stream to use instead.
        self.messages: asyncio.Queue[dict[str, object] | None] = asyncio.Queue()  # noqa: TID251
        self._loop = loop
        self._stdin = stdin
        self._stdout = stdout
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        """Read length-prefixed messages from stdin until Chrome closes it, or sends what isn't a JSON object."""
        try:
            while len(header := self._stdin.read(4)) == 4:
                message: object = json.loads(self._stdin.read(struct.unpack('=I', header)[0]))
                if not is_object(message):
                    break
                self._loop.call_soon_threadsafe(self.messages.put_nowait, message)
        finally:
            self._loop.call_soon_threadsafe(self.messages.put_nowait, None)

    def send(self, message: dict[str, object]) -> bool:
        """Write one message, or return False if it's too large for Chrome to accept.

        Only the event loop's thread calls this, so writes don't interleave.
        """
        data = json.dumps(message, separators=(',', ':')).encode()
        if len(data) > MAX_TO_CHROME:
            return False
        self._stdout.write(struct.pack('=I', len(data)) + data)
        self._stdout.flush()
        return True


async def upgrade(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: str) -> WebSocket:
    """Read the client's HTTP request and answer it: switch to WebSocket, or refuse and raise ValueError."""
    try:
        head = await reader.readuntil(b'\r\n\r\n')
    except asyncio.LimitOverrunError:
        raise ValueError('the HTTP request is too long') from None
    lines = head.decode('latin-1').split('\r\n')
    request = lines[0].split(' ')
    headers: dict[str, str] = {}
    for line in lines[1:]:
        name, _, value = line.partition(':')
        headers[name.strip().lower()] = value.strip()
    key = headers.get('sec-websocket-key')
    if (
        len(request) != 3
        or request[0] != 'GET'
        or not hmac.compare_digest(request[1].encode(), f'/{token}'.encode())
        or 'origin' in headers
        or not key
    ):
        writer.write(REFUSAL)
        await writer.drain()
        raise ValueError('refused: a wrong token, an Origin header or not a WebSocket request')
    accept = base64.b64encode(hashlib.sha1(key.encode() + WEBSOCKET_GUID).digest()).decode()
    writer.write(
        b'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
        + f'Sec-WebSocket-Accept: {accept}\r\n\r\n'.encode()
    )
    await writer.drain()
    return WebSocket(reader, writer)


class WebSocket:
    """One client's connection, after the HTTP upgrade."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """Wrap the streams of a connection whose upgrade has been answered."""
        self.reader = reader
        self.writer = writer

    async def receive(self) -> bytes:
        """The next text or binary message. Answers pings; raises ValueError when the connection is closed."""
        parts: list[bytes] = []
        size = 0
        while True:
            final, opcode, payload = await self._read_frame(MAX_FROM_CHROME - size)
            if opcode == 0x8:
                await self.close(1000)
            elif opcode == 0x9:
                await self._send_frame(0xA, payload)
            elif opcode in (0x0, 0x1, 0x2):
                size += len(payload)
                parts.append(payload)
                if final:
                    return b''.join(parts)

    async def _read_frame(self, limit: int) -> tuple[bool, int, bytes]:
        """Read one frame of at most `limit` bytes, and return whether it ends a message, its opcode and payload."""
        first, second = await self.reader.readexactly(2)
        length = second & 0x7F
        if length == 126:
            (length,) = struct.unpack('!H', await self.reader.readexactly(2))
        elif length == 127:
            (length,) = struct.unpack('!Q', await self.reader.readexactly(8))
        if not second & 0x80:
            await self.close(1002)  # clients must mask what they send
        if length > limit:
            await self.close(1009)
        mask = await self.reader.readexactly(4)
        payload = await self.reader.readexactly(length)
        if length:
            # One big-integer XOR, as a loop over the bytes is slow for large messages.
            key = (mask * (length // 4 + 1))[:length]
            payload = (int.from_bytes(payload, 'big') ^ int.from_bytes(key, 'big')).to_bytes(length, 'big')
        return bool(first & 0x80), first & 0x0F, payload

    async def send(self, message: dict[str, object]) -> None:
        """Send `message` as a JSON text message."""
        await self._send_frame(0x1, json.dumps(message, separators=(',', ':')).encode())

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        """Send one unmasked, unfragmented frame, as a server must."""
        n = len(payload)
        if n < 126:
            header = struct.pack('!BB', 0x80 | opcode, n)
        elif n < 65536:
            header = struct.pack('!BBH', 0x80 | opcode, 126, n)
        else:
            header = struct.pack('!BBQ', 0x80 | opcode, 127, n)
        self.writer.write(header + payload)
        await self.writer.drain()

    async def close(self, code: int) -> None:
        """Send a close frame with `code`, then raise ValueError to end the connection."""
        try:
            await self._send_frame(0x8, struct.pack('!H', code))
        except OSError:  # pragma: no cover
            pass
        raise ValueError(f'connection closed with code {code}')


def write_private(path: Path, data: dict[str, object]) -> None:
    """Write JSON that only the user can read, replacing the file whole so a client never reads half of it."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    partial = path.with_suffix('.tmp')
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(data, f)
    os.replace(partial, path)


def log(message: str) -> None:
    """Append a line to `cdp-relay.log`, as stdout is reserved for Chrome."""
    with open(state_dir() / 'cdp-relay.log', 'a', encoding='utf-8') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {os.getpid()} {message}\n')


if __name__ == '__main__':
    main()

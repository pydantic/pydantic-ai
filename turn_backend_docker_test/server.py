"""The sandbox: a server that stays up in the container and runs one `CodeMode` turn per `POST /turn`.

The body is a `TurnRequest` as JSON and the reply a `MontyTurn` as JSON. The Monty pool is created once, so a turn
only checks a session out of it.
"""

import asyncio
import json
import socket

from pydantic import TypeAdapter
from pydantic_monty import AsyncMonty, MountDir

from pydantic_ai_harness.code_mode import MontyTurn, TurnRequest, run_monty_session_turn

# The only writable path for a snippet: `/work` in the sandbox is `./workspace` on the host.
WORKSPACE = MountDir(host_path='/workspace', virtual_path='/work', mode='read-write')
HOST = socket.gethostname()


async def run_turn(pool: AsyncMonty, body: bytes) -> bytes:
    request = TypeAdapter(TurnRequest).validate_json(body)
    async with pool.checkout(
        limits=request.limits,
        type_check=request.type_check_stubs is not None,
        type_check_stubs=request.type_check_stubs,
    ) as session:
        turn = await run_monty_session_turn(session, request, mount=WORKSPACE)
    return TypeAdapter(MontyTurn).dump_json(turn)


async def respond(writer: asyncio.StreamWriter, status: str, body: bytes = b'') -> None:
    head = f'HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\nX-Sandbox-Host: {HOST}\r\nConnection: close\r\n\r\n'
    writer.write(head.encode() + body)
    await writer.drain()
    writer.close()


def handler(pool: AsyncMonty):
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request_line, *header_lines = (await reader.readuntil(b'\r\n\r\n')).decode().split('\r\n')
        headers = {k.lower(): v.strip() for k, _, v in (line.partition(':') for line in header_lines if line)}
        body = await reader.readexactly(int(headers.get('content-length', 0)))
        if request_line.startswith('GET /health'):
            await respond(writer, '200 OK', b'ok')
        elif request_line.startswith('POST /turn'):
            try:
                await respond(writer, '200 OK', await run_turn(pool, body))
            except Exception as exc:
                # A 500 is an unreachable or broken sandbox, which the backend raises.
                await respond(writer, '500 Internal Server Error', json.dumps(repr(exc)).encode())
        else:
            await respond(writer, '404 Not Found')

    return handle


async def main() -> None:
    async with AsyncMonty() as pool:
        server = await asyncio.start_server(handler(pool), '0.0.0.0', 8765)
        async with server:
            await server.serve_forever()


asyncio.run(main())

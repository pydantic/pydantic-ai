"""The dial logic of the loopback proxy the browser capabilities share: which checked addresses it tries, and how.

None of these is a VCR test: the relay is exercised directly over a loopback socket, so there is no provider request
to record.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine

import pytest

import pydantic_ai_harness._browser_egress as egress_module
import pydantic_ai_harness._browser_proxy as proxy_module
from pydantic_ai_harness._browser_egress import EgressPolicy
from pydantic_ai_harness._browser_proxy import ALLOW_EVERYTHING, PRIVATE_ADDRESS_BLOCK, socks_proxy
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness._socks_client import PUBLIC_ADDRESS, name, serve_echo, socks_connect

SECOND_ADDRESS = '93.184.216.35'
IPV6_ADDRESS = '2606:2800:220:1:248:1893:25c8:1946'
SECOND_IPV6_ADDRESS = '2606:2800:220:1:248:1893:25c8:1947'

Dial = Callable[[str, int], Coroutine[None, None, tuple[asyncio.StreamReader, asyncio.StreamWriter]]]


@pytest.fixture(autouse=True)
def fresh_resolution_cache() -> None:
    """The guard's answers are cached by name, so a name another test used would answer with that test's addresses."""
    egress_module.resolution_cache.clear()


def resolve_to(monkeypatch: pytest.MonkeyPatch, *addresses: str) -> list[str]:
    """Answer every lookup with `addresses`, and return the names looked up."""
    looked_up: list[str] = []

    async def lookup(host: str) -> tuple[str, ...]:
        looked_up.append(host)
        return addresses

    monkeypatch.setattr(egress_module, 'getaddrinfo', lookup)
    monkeypatch.setattr(proxy_module, 'STAGGER_SECONDS', 0.01)
    return looked_up


def dial_with(monkeypatch: pytest.MonkeyPatch, dial: Dial) -> list[str]:
    """Replace the connection the proxy opens, and return each host it was asked to connect to."""
    dialed: list[str] = []
    real_open_connection = asyncio.open_connection

    async def open_connection(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if host.startswith(('93.', '2606:')):
            dialed.append(host)
            return await dial(host, port)
        return await real_open_connection(host, port)

    monkeypatch.setattr(asyncio, 'open_connection', open_connection)
    return dialed


async def ask_for(port: int, host: str, destination_port: int) -> bytes:
    _, writer, reply = await socks_connect(port, name(host, destination_port))
    writer.close()
    await writer.wait_closed()
    return reply


@pytest.mark.parametrize('policy', [PRIVATE_ADDRESS_BLOCK, ALLOW_EVERYTHING], ids=['block', 'no-block'])
async def test_an_address_that_never_answers_does_not_hold_up_the_next(
    policy: EgressPolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each attempt dials an address from one lookup, so with the block on, only addresses that passed it."""
    looked_up = resolve_to(monkeypatch, PUBLIC_ADDRESS, SECOND_ADDRESS)
    stalled = asyncio.Event()
    cancelled: list[str] = []

    async def dial(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if host == PUBLIC_ADDRESS:
            try:
                await stalled.wait()
            except asyncio.CancelledError:
                cancelled.append(host)
                raise
        return await asyncio.open_connection('127.0.0.1', port)

    dialed = dial_with(monkeypatch, dial)
    async with serve_echo() as echo, socks_proxy(policy) as port:
        async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
            reply = await ask_for(port, 'stalled.example', echo.port)
    assert (reply[:2], dialed, cancelled, looked_up) == (
        b'\x05\x00',
        [PUBLIC_ADDRESS, SECOND_ADDRESS],
        [PUBLIC_ADDRESS],
        ['stalled.example'],
    )


@pytest.mark.parametrize('listens_on', ['127.0.0.1', '::1'])
@pytest.mark.parametrize('host', ['localhost', 'localhost.', 'app.localhost'])
async def test_a_localhost_name_reaches_both_loopback_addresses_without_the_block(
    host: str, listens_on: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chromium gives these names both addresses itself, so a server on either alone is reached without a lookup."""
    looked_up = resolve_to(monkeypatch, '127.0.0.1')

    async def close(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.close()

    async with await asyncio.start_server(close, listens_on, 0) as server, socks_proxy(ALLOW_EVERYTHING) as port:
        async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
            reply = await ask_for(port, host, server.sockets[0].getsockname()[1])
    assert (reply[:2], looked_up) == (b'\x05\x00', [])


async def test_a_name_the_lookup_cannot_answer_is_dialed_as_it_is_without_the_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def lookup(host: str) -> tuple[str, ...]:
        raise OSError('no answer')

    monkeypatch.setattr(egress_module, 'getaddrinfo', lookup)
    real_open_connection = asyncio.open_connection
    dialed: list[str] = []

    async def open_connection(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if host == 'unlisted.example':
            dialed.append(host)
            host = '127.0.0.1'
        return await real_open_connection(host, port)

    monkeypatch.setattr(asyncio, 'open_connection', open_connection)
    async with serve_echo() as echo, socks_proxy(ALLOW_EVERYTHING) as port:
        async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
            reply = await ask_for(port, 'unlisted.example', echo.port)
    assert (reply[:2], dialed) == (b'\x05\x00', ['unlisted.example'])


async def test_every_address_failing_closes_the_socket_unanswered(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve_to(monkeypatch, PUBLIC_ADDRESS, SECOND_ADDRESS, IPV6_ADDRESS, SECOND_IPV6_ADDRESS)

    async def dial(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        raise ConnectionRefusedError(host)

    dialed = dial_with(monkeypatch, dial)
    async with socks_proxy(PRIVATE_ADDRESS_BLOCK) as port:
        reply = await ask_for(port, 'refusing.example', 80)
    assert (reply, dialed) == (b'', [PUBLIC_ADDRESS, IPV6_ADDRESS, SECOND_ADDRESS, SECOND_IPV6_ADDRESS])


async def test_the_last_failure_is_reported_after_every_attempt_started(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve_to(monkeypatch, PUBLIC_ADDRESS, SECOND_ADDRESS)
    second_failed = asyncio.Event()

    async def dial(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if host == PUBLIC_ADDRESS:
            await second_failed.wait()
            for _ in range(10):  # real-wait: yield so the proxy sees the second failure before this one
                await asyncio.sleep(0)
            raise ConnectionRefusedError(host)
        second_failed.set()
        raise ConnectionRefusedError(host)

    dialed = dial_with(monkeypatch, dial)
    async with socks_proxy(PRIVATE_ADDRESS_BLOCK) as port:
        reply = await ask_for(port, 'late.example', 80)
    assert (reply, dialed) == (b'', [PUBLIC_ADDRESS, SECOND_ADDRESS])


async def test_the_attempt_that_loses_is_closed_and_the_connection_that_won_relays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolve_to(monkeypatch, PUBLIC_ADDRESS, SECOND_ADDRESS)
    first_may_return = asyncio.Event()
    writers: dict[str, asyncio.StreamWriter] = {}

    async def dial(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        connected = await asyncio.open_connection('127.0.0.1', port)
        writers[host] = connected[1]
        if host == PUBLIC_ADDRESS:
            await first_may_return.wait()
        else:
            first_may_return.set()
        return connected

    dial_with(monkeypatch, dial)
    async with serve_echo() as echo, socks_proxy(PRIVATE_ADDRESS_BLOCK) as port:
        reader, client, reply = await socks_connect(port, name('both.example', echo.port))
        client.write(b'x')
        await client.drain()
        echoed = await asyncio.wait_for(reader.read(1), READINESS_WAIT_TIMEOUT)
        closing = sorted(writer.is_closing() for writer in writers.values())
        client.close()
        await client.wait_closed()
    assert (reply[:2], echoed, closing) == (b'\x05\x00', b'x', [False, True])


async def test_a_long_answer_is_dialed_only_as_far_as_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve_to(monkeypatch, *(f'93.184.216.{n}' for n in range(1, 21)))

    async def dial(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        raise ConnectionRefusedError(host)

    dialed = dial_with(monkeypatch, dial)
    async with socks_proxy(PRIVATE_ADDRESS_BLOCK) as port:
        reply = await ask_for(port, 'long.example', 80)
    assert (reply, dialed) == (b'', [f'93.184.216.{n}' for n in range(1, 9)])


async def test_a_mixed_answer_keeps_both_families_within_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve_to(
        monkeypatch,
        *(f'93.184.216.{n}' for n in range(1, 13)),
        *(f'2606:2800:220:1:248:1893:25c8:{n:x}' for n in range(1, 13)),
    )

    async def dial(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        raise ConnectionRefusedError(host)

    dialed = dial_with(monkeypatch, dial)
    async with socks_proxy(PRIVATE_ADDRESS_BLOCK) as port:
        await ask_for(port, 'mixed.example', 80)
    assert [':' in host for host in dialed] == [False, True] * 4


async def test_no_more_than_four_attempts_are_open_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve_to(monkeypatch, *(f'93.184.216.{n}' for n in range(1, 21)))
    four_open = asyncio.Event()
    open_now = 0
    most_open = 0

    async def dial(host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        nonlocal open_now, most_open
        open_now += 1
        most_open = max(most_open, open_now)
        if open_now == 4:
            four_open.set()
        await four_open.wait()
        open_now -= 1
        raise ConnectionRefusedError(host)

    dialed = dial_with(monkeypatch, dial)
    async with socks_proxy(PRIVATE_ADDRESS_BLOCK) as port:
        await ask_for(port, 'stalled.example', 80)
    assert (most_open, len(dialed)) == (4, 8)

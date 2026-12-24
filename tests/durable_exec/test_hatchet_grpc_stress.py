"""TEMPORARY: load the embedded Hatchet engine's gRPC replies to reproduce the "Wire format was corrupt" flake (#19876).

Reverted before the PR is marked ready.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import anyio
import pytest

from ..conftest import try_import

with try_import() as imports_successful:
    from hatchet_sdk import Context, Hatchet, Standalone

    from .hatchet_worker import Prompt, embedded_hatchet_worker

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='hatchet not installed'),
    pytest.mark.xdist_group(name='hatchet'),
]

_OPERATIONS = 3000
_CONCURRENCY = 64


def _build(hatchet: Hatchet) -> tuple[tuple[Hatchet, Standalone[Prompt, dict[str, str]]], list[Any]]:
    @hatchet.task(name='pydantic_ai_test_grpc_stress', input_validator=Prompt)
    async def echo(input: Prompt, ctx: Context) -> dict[str, str]:
        return {'prompt': input.prompt}

    return (hatchet, echo), [echo]


@pytest.fixture(scope='module')
def app(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Hatchet, Standalone[Prompt, dict[str, str]]]]:
    with embedded_hatchet_worker(tmp_path_factory, _build) as app:
        yield app


@pytest.fixture(autouse=True, scope='module')
async def shared_event_loop(anyio_backend: str) -> AsyncIterator[None]:
    yield


async def test_replies_decode_under_load(
    app: tuple[Hatchet, Standalone[Prompt, dict[str, str]]], caplog: pytest.LogCaptureFixture
) -> None:
    hatchet, echo = app
    failures: list[str] = []
    limiter = anyio.Semaphore(_CONCURRENCY)

    async def one(i: int) -> None:
        async with limiter:
            try:
                kind = i % 4
                if kind == 0:
                    event = await hatchet.events.aio_push('grpc-stress', {'i': i, 'pad': 'x' * (i % 512)})
                    assert event is not None
                elif kind == 1:
                    event = await anyio.to_thread.run_sync(
                        lambda: hatchet.events.push('grpc-stress', {'i': i, 'pad': 'y' * (i % 512)})
                    )
                    assert event is not None
                elif kind == 2:
                    await echo.aio_run(Prompt(prompt=f'p{i}'), wait_for_result=False)
                else:
                    assert await echo.aio_run(Prompt(prompt=f'p{i}')) == {'prompt': f'p{i}'}
            except Exception as error:  # pragma: no cover
                failures.append(f'{i % 4}: {type(error).__name__}: {error}')

    with caplog.at_level(logging.ERROR), anyio.move_on_after(200):
        async with anyio.create_task_group() as group:
            for i in range(_OPERATIONS):
                group.start_soon(one, i)

    undecodable = [record.getMessage() for record in caplog.records if 'Undecodable gRPC reply' in record.getMessage()]
    assert not undecodable and not failures, '\n'.join([*undecodable, *failures[:20], f'{len(failures)} failures'])

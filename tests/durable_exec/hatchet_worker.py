"""An embedded Hatchet engine and a worker for the `HatchetDurability` test modules, which each serve their own tasks."""

from __future__ import annotations

import asyncio
import logging
import shlex
import signal
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

import anyio
import grpc._common
import psycopg
import pytest
from hatchet_sdk import ClientConfig, Hatchet, Standalone, TTLBasedIdempotencyConfig, Worker, embedded
from hatchet_sdk.clients.listeners.run_event_listener import RunEventListener
from hatchet_sdk.config import EmbeddedHatchetConfig
from hatchet_sdk.contracts.v1 import workflows_pb2
from hatchet_sdk.exceptions import IdempotencyCollisionError
from hatchet_sdk.runnables.types import ValidTaskReturnType
from hatchet_sdk.runnables.workflow import TaskRunRef
from hatchet_sdk.utils.api_auth import create_authorization_header
from pydantic import BaseModel, Field

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..hatchet_utils import EMBEDDED_ENGINE_CHECKSUMS, EMBEDDED_ENGINE_VERSION

T = TypeVar('T')

_logger = logging.getLogger(__name__)


class Prompt(BaseModel):
    prompt: str
    trigger_id: str = Field(default_factory=lambda: uuid4().hex)
    """Different for every `Prompt` a test creates, and the same when the client sends one trigger again."""


OutputT = TypeVar('OutputT', bound='ValidTaskReturnType')


def one_run_per_prompt() -> TTLBasedIdempotencyConfig:
    """The idempotency key of a durable task whose test counts what its run did: see `start`."""
    # TTL, not status: the engine releases a status key when the run finishes, which can be before the second trigger.
    return TTLBasedIdempotencyConfig(key_expression='input.trigger_id', ttl=timedelta(hours=1))


# Connection settings of the bundled Postgres instance the sidecar starts for this test engine.
_BUNDLED_POSTGRES_USER = 'postgres'
_BUNDLED_POSTGRES_PASSWORD = 'postgres'
_BUNDLED_POSTGRES_DATABASE = 'hatchet'


class DurableEventLogKind(StrEnum):
    RUN = 'RUN'
    WAIT_FOR = 'WAIT_FOR'
    MEMO = 'MEMO'


@dataclass(frozen=True)
class DurableEventLogEntry:
    """One entry of a durable task's event log: the two fields the tests read."""

    node_id: int
    kind: DurableEventLogKind


def _bundled_postgres_port(data_dir: Path) -> int:
    """The port the bundled Postgres recorded at startup, from its `postmaster.opts` in the data directory."""
    args = shlex.split((data_dir / 'data' / 'postmaster.opts').read_text())
    return int(args[args.index('-p') + 1])


async def durable_event_log(hatchet: Hatchet, task_external_id: str) -> list[DurableEventLogEntry]:
    """Read the durable event log from the engine's bundled Postgres.

    Joins the entry rows to their task row by external id, in the database the engine was configured with.
    """

    def list_entries() -> list[DurableEventLogEntry]:
        embedded = hatchet.runs.client_config.embedded
        if embedded is None:
            raise RuntimeError('durable_event_log needs the embedded engine configuration')
        # With no database_url of its own, the engine serves from its bundled Postgres instance.
        if embedded.database_url:
            conn_context = psycopg.connect(embedded.database_url)
        else:
            assert embedded.postgres_data_dir is not None
            conn_context = psycopg.connect(
                host='127.0.0.1',
                port=_bundled_postgres_port(Path(embedded.postgres_data_dir)),
                user=_BUNDLED_POSTGRES_USER,
                password=_BUNDLED_POSTGRES_PASSWORD,
                dbname=_BUNDLED_POSTGRES_DATABASE,
            )
        with conn_context as conn:
            rows = conn.execute(
                """
                SELECT e.node_id, e.kind
                FROM v1_durable_event_log_entry AS e
                JOIN v1_task AS t
                  ON t.id = e.durable_task_id
                 AND t.inserted_at = e.durable_task_inserted_at
                 AND t.tenant_id = e.tenant_id
                WHERE t.external_id = %s
                ORDER BY e.branch_id, e.node_id
                """,
                (task_external_id,),
            ).fetchall()
        return [DurableEventLogEntry(node_id=int(node_id), kind=DurableEventLogKind(kind)) for node_id, kind in rows]

    return await anyio.to_thread.run_sync(list_entries)


async def reset_durable_task(hatchet: Hatchet, task_external_id: str, *, node_id: int, branch_id: int = 1) -> None:
    """Reset a durable task to replay from `node_id`, through the `BranchDurableTask` gRPC."""

    def reset() -> None:
        v1 = hatchet.runs._admin_client  # pyright: ignore[reportPrivateUsage]
        client = v1._get_or_create_v1_client()  # pyright: ignore[reportPrivateUsage]
        client.BranchDurableTask(
            workflows_pb2.BranchDurableTaskRequest(
                task_external_id=task_external_id, node_id=node_id, branch_id=branch_id
            ),
            metadata=create_authorization_header(v1.token),
        )

    await anyio.to_thread.run_sync(reset)


async def finished_in_olap(hatchet: Hatchet, workflow_run_id: str) -> None:
    """Wait until Hatchet's OLAP tables hold a single-task run's final status, so `durable_event_log` can read it.

    `aio_result()` returns once the engine's core tables hold the result, but the entry rows
    `durable_event_log` reads are filled in afterwards, so a read right after `aio_result()` can miss the run's
    last entries. The run's event stream ends on the `workflow-run-finished` event the OLAP controller
    publishes once it has committed the task's final status. Call this before `aio_result()`, while the run
    still has its child tasks to go: opened after the core tables finalize the run, the stream ends at once on
    their status.
    """
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async for _ in RunEventListener(hatchet.runs.client_config, workflow_run_id=workflow_run_id):
            pass


async def start(run: Standalone[Prompt, OutputT], prompt: str = 'hi') -> TaskRunRef[Prompt, OutputT]:
    """Start one run of `run`, a durable task with the `one_run_per_prompt` key.

    The client sends a trigger again when it can't read the engine's reply, although the engine may have started the
    run. The engine rejects the second trigger and names that run, so only one run records what it did.
    """
    try:
        return await run.aio_run(Prompt(prompt=prompt), wait_for_result=False)
    except IdempotencyCollisionError as collision:
        return run.get_run_ref(collision.existing_run_external_id)


@contextmanager
def embedded_hatchet_worker(
    tmp_path_factory: pytest.TempPathFactory, build: Callable[[Hatchet], tuple[T, list[Any]]]
) -> Generator[T]:
    """An embedded Hatchet engine and a worker serving the workflows `build` returns, yielding what else it returns."""
    # A data directory of its own, so the tests never share a database with a developer's embedded engine, and
    # durable streams enabled for the tenant the engine creates in it. The engine reads the setting from the
    # environment it inherits.
    data_dir = tmp_path_factory.mktemp('hatchet') / 'postgres'
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv('SERVER_DEFAULT_TENANT_ENTITLEMENT_DURABLE_STREAMS', 'true')
        embedded_config = EmbeddedHatchetConfig(
            version=EMBEDDED_ENGINE_VERSION,
            checksum=EMBEDDED_ENGINE_CHECKSUMS[embedded._sidecar_asset_name()],  # pyright: ignore[reportPrivateUsage]
            postgres_data_dir=str(data_dir),
            start_api=False,
        )
        hatchet = Hatchet.from_embedded(ClientConfig(embedded=embedded_config))
    app, workflows = build(hatchet)
    # The worker installs its own signal handlers; put pytest's back once it's done.
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGQUIT)}
    worker: Worker = hatchet.worker('pydantic-ai-test-worker', workflows=workflows)
    # Wait for the worker to start its action listener process during setup, where its launch belongs to this
    # module's fixture rather than to the first test.
    listener_started = threading.Event()
    start_listener = worker._start_action_listener  # pyright: ignore[reportPrivateUsage]

    def start_action_listener() -> Any:
        process = start_listener()
        listener_started.set()
        return process

    worker._start_action_listener = start_action_listener  # pyright: ignore[reportPrivateUsage]
    thread = threading.Thread(target=worker.start, daemon=True)
    thread.start()
    try:
        # real-wait: waits for the Hatchet worker thread to start its action listener before the first test runs
        assert listener_started.wait(READINESS_WAIT_TIMEOUT), f'Hatchet worker did not start: {worker.status}'
        with reporting_undecodable_replies():
            yield app
    finally:
        _stop_worker(worker, thread)
        sidecars = list(embedded._active_sidecars)  # pyright: ignore[reportPrivateUsage]
        hatchet.stop_embedded()
        # TODO: `EmbeddedSidecar.stop()` leaves the sidecar's stdin pipe open; drop this once a release closes it.
        for sidecar in sidecars:
            if sidecar.process.stdin is not None:  # pragma: no branch
                sidecar.process.stdin.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


@contextmanager
def reporting_undecodable_replies() -> Generator[None]:
    """Log the bytes of a gRPC reply the client can't decode, which grpc turns into `None` for the SDK to fail on.

    The embedded engine's replies have occasionally failed to decode with "Wire format was corrupt" (#19876, #20139),
    after which the SDK fails later on an attribute of `None`. grpc only logs the decode error, not the message, so
    this logs what arrived, for the test's captured log to show the cause the next time it happens.
    """
    deserialize = grpc._common.deserialize

    def deserialize_or_report(serialized_message: bytes, deserializer: Callable[[bytes], Any] | None) -> Any:
        message = deserialize(serialized_message, deserializer)
        if message is None and deserializer is not None:
            _logger.error(
                'Undecodable gRPC reply for %s in thread %s: %d bytes, gzip magic %s, head %s, tail %s',
                getattr(deserializer, '__qualname__', repr(deserializer)),
                threading.current_thread().name,
                len(serialized_message),
                serialized_message[:2] == b'\x1f\x8b',
                serialized_message[:96].hex(),
                serialized_message[-48:].hex(),
            )
        return message

    with pytest.MonkeyPatch.context() as monkeypatch:
        # Both the sync channel and `grpc.aio` look the function up on the module at each call.
        monkeypatch.setattr(grpc._common, 'deserialize', deserialize_or_report)
        yield


def _stop_worker(worker: Worker, thread: threading.Thread) -> None:
    """Stop the worker started in `thread`, terminating its processes if a graceful exit doesn't finish."""
    loop = worker._loop  # pyright: ignore[reportPrivateUsage]
    if loop is None or not loop.is_running():  # pragma: no cover
        return
    exiting = asyncio.run_coroutine_threadsafe(worker._exit_gracefully(), loop)  # pyright: ignore[reportPrivateUsage]
    try:
        exiting.result(timeout=10)  # real-wait: how long a graceful exit gets before the worker is stopped by force
    except TimeoutError:
        # `_exit_forcefully` ends with `sys.exit`, so do what it does short of that.
        worker._terminate_processes()  # pyright: ignore[reportPrivateUsage]
        loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=READINESS_WAIT_TIMEOUT)

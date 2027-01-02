"""The workspace conformance suite for `KubernetesSandboxBackend`, against real sandboxd.

The unit suite in `tests/harness/kubernetes_sandbox` runs against a Python stand-in for sandboxd.
This file runs the same rules against the real daemon, so what only the daemon can answer is
checked here: how `Start` streams and ends through the SDK's `commands.start()`, that cancelling a
call kills the command's process group, and how sandboxd shuts down with a command running.

Only the Kubernetes side is stood in for: each claim starts its own `sandboxd` process with its own
root directory, the way each claimed pod runs one, and deleting the claim stops it with SIGTERM, as
the kubelet stops a deleted pod, and removes the directory. Claims, warm pools and
`kubectl port-forward` need a cluster: `tests/harness/kubernetes_sandbox/test_kubernetes_live.py` runs against one.

Run with `make integration-kubernetes` after building sandboxd from a release tag:

    GOBIN="$PWD/.bin" go install sigs.k8s.io/agent-sandbox/packages/sandboxd/cmd/sandboxd@v1.0.11
    SANDBOXD_BIN="$PWD/.bin/sandboxd" make integration-kubernetes

Without the binary the tests skip, unless `SANDBOXD_REQUIRE_LIVE` is set (CI does), where a missing
binary fails instead: a job that tested nothing must not pass as a silent skip.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import socket
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path

import anyio
import grpc.aio
import httpx
import pytest
from k8s_agent_sandbox.async_connector import AsyncSandboxConnector
from k8s_agent_sandbox.commands.async_command_executor import AsyncCommandExecutor

from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite
from pydantic_ai_harness.kubernetes_sandbox import KubernetesSandbox, KubernetesSandboxBackend

SANDBOXD = os.environ.get('SANDBOXD_BIN') or shutil.which('sandboxd')


@pytest.fixture
def anyio_backend() -> str:
    """Run once under asyncio, the only loop `grpc.aio` and the SDK support."""
    return 'asyncio'


@pytest.fixture(autouse=True)
def _require_sandboxd() -> None:
    if SANDBOXD is not None:
        return
    reason = 'needs a sandboxd binary on PATH or in SANDBOXD_BIN'
    if os.getenv('SANDBOXD_REQUIRE_LIVE'):
        pytest.fail(f'SANDBOXD_REQUIRE_LIVE is set, but the tests cannot run: they {reason}.')
    pytest.skip(reason)


class Daemon:
    """One `sandboxd` process, as one claimed pod runs it."""

    def __init__(self, root: Path) -> None:
        assert SANDBOXD is not None
        self.root = root
        root.mkdir(parents=True)
        # Both sockets stay bound until both ports are picked: the kernel can hand a port it just
        # released to the next bind, and sandboxd exits when its gRPC and REST ports are equal.
        with socket.socket() as grpc_sock, socket.socket() as rest_sock:
            grpc_sock.bind(('127.0.0.1', 0))
            rest_sock.bind(('127.0.0.1', 0))
            self.grpc_port, rest_port = grpc_sock.getsockname()[1], rest_sock.getsockname()[1]
        self.process = subprocess.Popen(
            [
                SANDBOXD,
                f'--root-dir={root}',
                '--listen-host=127.0.0.1',
                f'--grpc-port={self.grpc_port}',
                f'--rest-port={rest_port}',
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.health = f'http://127.0.0.1:{rest_port}/v1/health'

    async def ready(self) -> None:
        async with httpx.AsyncClient() as client:
            with anyio.fail_after(30):
                while True:
                    try:
                        if (await client.get(self.health)).status_code == 200:
                            return
                    except httpx.TransportError:
                        pass
                    assert self.process.poll() is None, 'sandboxd exited during startup'
                    await anyio.sleep(0.05)

    def stop(self) -> None:
        # Deleting a pod sends its container SIGTERM, and sandboxd passes it on to the commands it runs.
        # Past the grace period the kubelet kills what is left; sandboxd starts each command in its own
        # process group, which killing the daemon leaves running, so those go too.
        children = subprocess.run(['pgrep', '-P', str(self.process.pid)], capture_output=True, text=True).stdout
        self.process.send_signal(signal.SIGTERM)
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        for pid in children.split():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(int(pid), signal.SIGKILL)
        shutil.rmtree(self.root, ignore_errors=True)


class Cluster:
    """The agent-sandbox SDK's view of a cluster: claims, each served by its own `Daemon`."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.claims: dict[tuple[str, str], Daemon] = {}

    def client(self, **config: object) -> Client:
        """Stands in for the `AsyncSandboxClient` class: the backend constructs clients through this."""
        return Client(self)

    def close(self) -> None:
        for daemon in self.claims.values():
            daemon.stop()


class Client:
    """The SDK's `AsyncSandboxClient`: claims start a `Daemon`, attaching finds one."""

    def __init__(self, cluster: Cluster) -> None:
        self.cluster = cluster
        self.channels: list[grpc.aio.Channel] = []
        self.k8s_helper = Helper(cluster)

    async def create_sandbox(
        self, warmpool: str, namespace: str = 'default', *, claim_name: str, **kwargs: object
    ) -> Sandbox:
        daemon = Daemon(self.cluster.base / namespace / claim_name)
        self.cluster.claims[namespace, claim_name] = daemon
        await daemon.ready()
        return Sandbox(self, namespace, claim_name)

    async def get_sandbox(self, claim_name: str, namespace: str = 'default') -> Sandbox:
        from k8s_agent_sandbox.exceptions import SandboxNotFoundError

        if (namespace, claim_name) not in self.cluster.claims:
            raise SandboxNotFoundError(f"SandboxClaim '{claim_name}' not found")
        return Sandbox(self, namespace, claim_name)

    async def close(self) -> None:
        for channel in self.channels:
            await channel.close()


class Helper:
    """The SDK's `AsyncK8sHelper`: a claim and the Sandbox it binds share a name here."""

    def __init__(self, cluster: Cluster) -> None:
        self.cluster = cluster

    async def get_sandbox_claim(self, name: str, namespace: str) -> dict[str, str] | None:
        return {} if (namespace, name) in self.cluster.claims else None

    async def get_sandbox(self, name: str, namespace: str) -> dict[str, str] | None:
        return {} if (namespace, name) in self.cluster.claims else None

    async def delete_sandbox_claim(self, name: str, namespace: str) -> None:
        daemon = self.cluster.claims.pop((namespace, name), None)
        if daemon is not None:
            # Off the event loop: it waits for the daemon and its commands to exit.
            await anyio.to_thread.run_sync(daemon.stop)


class Sandbox:
    """The SDK's `AsyncSandbox`, as much as the backend uses.

    `commands` is the SDK's own executor, so commands reach the daemon through its real `commands.start()`.
    """

    def __init__(self, client: Client, namespace: str, claim_name: str) -> None:
        self.client = client
        self.namespace = namespace
        self.claim_name = claim_name
        self.sandbox_id = claim_name
        self.k8s_helper = client.k8s_helper
        self.connector = Connector(self)
        self.commands = AsyncCommandExecutor(self.connector, tracer=None, trace_service_name='sandbox-client')


class Connector(AsyncSandboxConnector):
    """The SDK's connector, as much of it as `commands.start()` calls: a gRPC channel to the claim's `Daemon`.

    It overrides every method the executor calls and skips the SDK's constructor, which needs a cluster.
    """

    def __init__(self, sandbox: Sandbox) -> None:
        self.sandbox = sandbox

    def is_sandboxd(self) -> bool:
        return True

    async def connect(self) -> str:
        return f'http://127.0.0.1:{self._daemon().grpc_port}'

    async def invalidate_sandboxd_transport(
        self, channel: grpc.aio.Channel | None, *, transport_token: object | None = None
    ) -> None:
        pass

    async def grpc_channel(self) -> grpc.aio.Channel:
        channel = grpc.aio.insecure_channel(f'127.0.0.1:{self._daemon().grpc_port}')
        self.sandbox.client.channels.append(channel)
        return channel

    def _daemon(self) -> Daemon:
        return self.sandbox.client.cluster.claims[self.sandbox.namespace, self.sandbox.claim_name]


@pytest.fixture
def cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cluster]:
    """Replace the SDK's client with one whose claims are served by real sandboxd processes."""
    fake = Cluster(tmp_path.resolve())
    monkeypatch.setattr('pydantic_ai_harness.kubernetes_sandbox._backend.AsyncSandboxClient', fake.client)
    yield fake
    fake.close()


class TestLiveSandboxdConformance(WorkspaceBackendSuite):
    """Every conformance rule, against claims served by real sandboxd."""

    @pytest.fixture
    async def created(self, cluster: Cluster) -> AsyncIterator[list[KubernetesSandboxBackend]]:
        backends: list[KubernetesSandboxBackend] = []
        yield backends
        for backend in backends:
            await backend.aclose()

    @pytest.fixture
    def fresh_backend(self, created: list[KubernetesSandboxBackend]) -> Callable[[], WorkspaceBackend]:
        def make() -> WorkspaceBackend:
            backend = KubernetesSandboxBackend(warm_pool='pool', namespace='agents')
            created.append(backend)
            return backend

        return make

    @pytest.fixture
    def backend(self, fresh_backend: Callable[[], WorkspaceBackend]) -> WorkspaceBackend:
        return fresh_backend()

    @pytest.fixture
    def attach_backend(self, created: list[KubernetesSandboxBackend]) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        def attach(ref: WorkspaceRef) -> WorkspaceBackend:
            backend = KubernetesSandboxBackend(ref=ref)
            created.append(backend)
            return backend

        return attach

    @pytest.fixture
    def destroy_environment(self) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        async def destroy(backend: WorkspaceBackend) -> None:
            assert backend.ref is not None
            await KubernetesSandbox(warm_pool='pool', namespace='agents').destroy(backend.ref)

        return destroy

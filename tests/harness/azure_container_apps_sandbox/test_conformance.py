"""Pydantic AI's workspace backend conformance suite, run against `AzureContainerAppsSandboxBackend`.

`TestFakeAzureContainerAppsSandboxBackend` runs on POSIX hosts, over the fake SDK in `fake_azure.py`.
`TestLiveAzureContainerAppsSandboxBackend` runs the same rules against a real sandbox group and is gated in
`conftest.py`. Run it locally with `PYDANTIC_AI_HARNESS_AZURE_CONTAINER_APPS_LIVE=1 pytest -m azure_container_apps_live`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack
from typing import ParamSpec

import anyio
import pytest
from azure.containerapps.sandbox import endpoint_for_region
from azure.containerapps.sandbox.aio import SandboxClient, SandboxGroupClient
from azure.core.exceptions import ServiceResponseError
from azure.identity.aio import DefaultAzureCredential

from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox, AzureContainerAppsSandboxBackend

from .._startup_spans import StartupSpanCases
from .fake_azure import FakeAzure


def _attach(ref: WorkspaceRef) -> WorkspaceBackend:
    return AzureContainerAppsSandboxBackend(ref=ref)


async def _destroy(backend: WorkspaceBackend) -> None:
    assert isinstance(backend, AzureContainerAppsSandboxBackend) and backend.ref is not None
    await AzureContainerAppsSandbox[None]().destroy(backend.ref)


@pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')
class TestFakeAzureContainerAppsSandboxBackend(WorkspaceBackendSuite, StartupSpanCases):
    @pytest.fixture
    async def backend(self, fake_azure: FakeAzure) -> AsyncIterator[AzureContainerAppsSandboxBackend]:
        backend = AzureContainerAppsSandboxBackend(working_dir=str(fake_azure.root))
        yield backend
        await backend.aclose()

    @pytest.fixture
    def fresh_backend(self, fake_azure: FakeAzure) -> Callable[[], WorkspaceBackend]:
        return lambda: AzureContainerAppsSandboxBackend(working_dir=str(fake_azure.root))

    @pytest.fixture
    def attach_backend(self) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        return _attach

    @pytest.fixture
    def destroy_environment(self) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        return _destroy


# The live tier runs without coverage; in CI only its gate runs, to skip it.
@pytest.mark.azure_container_apps_live
class TestLiveAzureContainerAppsSandboxBackend(WorkspaceBackendSuite):  # pragma: lax no cover
    # One shared async client + credential for the class avoids signing in per rule.
    @pytest.fixture(scope='class')
    @classmethod
    async def live_client(cls) -> AsyncIterator[SandboxGroupClient]:
        endpoint = os.environ.get('AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT') or endpoint_for_region(
            os.environ['AZURE_CONTAINERAPPS_SANDBOX_REGION']
        )
        async with (
            DefaultAzureCredential(process_timeout=60) as credential,
            SandboxGroupClient(
                endpoint,
                credential,
                subscription_id=os.environ['AZURE_SUBSCRIPTION_ID'],
                resource_group=os.environ['AZURE_RESOURCE_GROUP'],
                sandbox_group=os.environ['AZURE_CONTAINERAPPS_SANDBOX_GROUP'],
            ) as client,
        ):
            # Sign in here, where the client caches the token: `AzureCliCredential` makes a blocking call, which the
            # suite refuses inside a test.
            async for _ in client.list_sandboxes():
                break
            yield client

    @pytest.fixture(scope='class')
    @classmethod
    async def backend(cls, live_client: SandboxGroupClient) -> AsyncIterator[AzureContainerAppsSandboxBackend]:
        backend = AzureContainerAppsSandboxBackend(client=live_client)
        try:
            await backend.get_sandbox()
            yield backend
        finally:
            if backend.ref is not None:
                await AzureContainerAppsSandbox[None](client=live_client).destroy(backend.ref)

    @pytest.fixture
    async def fresh_backend(self, live_client: SandboxGroupClient) -> AsyncIterator[Callable[[], WorkspaceBackend]]:
        async with AsyncExitStack() as cleanups:

            def create() -> WorkspaceBackend:
                backend = AzureContainerAppsSandboxBackend(client=live_client)

                async def cleanup() -> None:
                    if backend.ref is not None:
                        await AzureContainerAppsSandbox[None](client=live_client).destroy(backend.ref)

                cleanups.push_async_callback(cleanup)
                return backend

            yield create

    @pytest.fixture
    def attach_backend(self, live_client: SandboxGroupClient) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        return lambda ref: AzureContainerAppsSandboxBackend(client=live_client, ref=ref)

    @pytest.fixture
    def destroy_environment(self, live_client: SandboxGroupClient) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        async def destroy(backend: WorkspaceBackend) -> None:
            assert isinstance(backend, AzureContainerAppsSandboxBackend) and backend.ref is not None
            await AzureContainerAppsSandbox[None](client=live_client).destroy(backend.ref)

        return destroy

    # What the shared rules cannot reach: how the service itself refuses, resumes and looks up a sandbox.

    async def test_a_sandbox_azure_stopped_resumes_on_the_next_operation(
        self, fresh_backend: Callable[[], WorkspaceBackend]
    ) -> None:
        backend = fresh_backend()
        assert isinstance(backend, AzureContainerAppsSandboxBackend)
        sandbox = await backend.get_sandbox()

        async def stop() -> None:
            await (await sandbox.begin_stop()).result()  # pyright: ignore[reportUnknownMemberType]

        # Each stop falls inside the idle window, so only the service's refusal can tell the backend to resume.
        await stop()
        await backend.write_bytes('/tmp/note', b'kept')
        await stop()
        assert await backend.read_bytes('/tmp/note') == b'kept'
        await stop()
        assert (await backend.run(['cat', '/tmp/note'])).stdout == 'kept'

        # The default `Memory` suspend keeps processes, so a command carries on where it was.
        async with anyio.create_task_group() as tasks:

            async def stop_mid_command() -> None:
                with anyio.fail_after(30):  # real-wait: live Azure sandbox command startup
                    while not await backend.exists('/tmp/started'):  # real-wait: polling live sandbox marker file
                        await anyio.sleep(0.2)
                await stop()

            tasks.start_soon(stop_mid_command)
            result = await backend.run('touch /tmp/started; sleep 8; echo finished', shell=True, timeout=90)
            assert (result.exit_code, result.stdout) == (0, 'finished\n')

    async def test_a_create_whose_response_is_lost_is_found_by_its_label(
        self,
        live_client: SandboxGroupClient,
        fresh_backend: Callable[[], WorkspaceBackend],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        create_sandbox = live_client.create_sandbox
        created: list[str] = []

        _P = ParamSpec('_P')

        def wrap_create(fn: Callable[_P, Awaitable[SandboxClient]]) -> Callable[_P, Awaitable[SandboxClient]]:
            async def lose_the_response(*args: _P.args, **kwargs: _P.kwargs) -> SandboxClient:
                created.append((await fn(*args, **kwargs)).sandbox_id)
                raise ServiceResponseError('response lost')

            return lose_the_response

        backend = fresh_backend()
        assert isinstance(backend, AzureContainerAppsSandboxBackend)
        monkeypatch.setattr(live_client, 'create_sandbox', wrap_create(create_sandbox))
        try:
            with pytest.raises(ServiceResponseError):
                await backend.exists('/')
            assert await backend.exists('/')
            assert backend.ref is not None and [backend.ref.id] == created
        finally:
            for sandbox_id in created:
                await AzureContainerAppsSandbox[None](client=live_client).destroy(
                    WorkspaceRef(provider='azure-container-apps', id=sandbox_id)
                )

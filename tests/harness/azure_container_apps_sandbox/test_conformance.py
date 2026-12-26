"""Pydantic AI's workspace backend conformance suite, run against `AzureContainerAppsSandboxBackend`.

`TestFakeAzureContainerAppsSandboxBackend` runs on POSIX hosts, over the fake SDK in `fake_azure.py`.
`TestLiveAzureContainerAppsSandboxBackend` runs the same rules against a real sandbox group and is gated in
`conftest.py`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack

import pytest
from azure.containerapps.sandbox import endpoint_for_region
from azure.containerapps.sandbox.aio import SandboxGroupClient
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

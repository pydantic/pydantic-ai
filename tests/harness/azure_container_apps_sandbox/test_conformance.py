"""Pydantic AI's workspace backend conformance suite, run against `AzureContainerAppsSandboxBackend`.

`TestFakeAzureContainerAppsSandboxBackend` runs on POSIX hosts, over the fake SDK in `fake_azure.py`, where commands
and file calls act on the host. `TestLiveAzureContainerAppsSandboxBackend` runs the same rules against a real sandbox
group and is gated in `conftest.py`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest

from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox, AzureContainerAppsSandboxBackend

from .fake_azure import FakeAzure


def _attach(ref: WorkspaceRef) -> WorkspaceBackend:
    return AzureContainerAppsSandboxBackend(ref=ref)


async def _destroy(backend: WorkspaceBackend) -> None:
    assert isinstance(backend, AzureContainerAppsSandboxBackend) and backend.ref is not None
    await AzureContainerAppsSandbox[None]().destroy(backend.ref)


@pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')
class TestFakeAzureContainerAppsSandboxBackend(WorkspaceBackendSuite):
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
    @pytest.fixture
    async def backend(self) -> AsyncIterator[AzureContainerAppsSandboxBackend]:
        backend = AzureContainerAppsSandboxBackend()
        try:
            yield backend
        finally:
            if backend.ref is not None:
                await AzureContainerAppsSandbox[None]().destroy(backend.ref)
            await backend.aclose()

    @pytest.fixture
    def attach_backend(self) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        return _attach

    @pytest.fixture
    def destroy_environment(self) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        return _destroy

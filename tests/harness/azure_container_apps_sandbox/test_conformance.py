"""Pydantic AI's workspace backend conformance suite, run against `AzureContainerAppsSandboxBackend`.

`TestFakeAzureContainerAppsSandboxBackend` runs on POSIX hosts, over the fake SDK in `fake_azure.py`, where commands
and file calls act on the host. `TestLiveAzureContainerAppsSandboxBackend` runs the same rules against a real sandbox
group and is gated in `conftest.py`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import AsyncExitStack

import pytest

from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox, AzureContainerAppsSandboxBackend

from .fake_azure import FakeAzure
from .signin_live import use_shared_live_credential


def _attach(ref: WorkspaceRef) -> WorkspaceBackend:
    return AzureContainerAppsSandboxBackend(ref=ref)


async def _delete_and_close(backend: AzureContainerAppsSandboxBackend) -> None:  # pragma: no cover - live tier
    try:
        if backend.ref is not None:
            await AzureContainerAppsSandbox[None]().destroy(backend.ref)
    finally:
        await backend.aclose()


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
    # One sign-in for the class: each backend without `client=` builds its own credential, and on a developer machine
    # each would start the Azure CLI again.
    @pytest.fixture(scope='class', autouse=True)
    @classmethod
    def signed_in(cls) -> Iterator[None]:
        with pytest.MonkeyPatch.context() as monkeypatch:
            use_shared_live_credential(monkeypatch)
            yield

    # Class-scoped so the rules share one sandbox instead of creating one each; the suite runs its destroy rule last.
    @pytest.fixture(scope='class')
    @classmethod
    async def backend(cls, signed_in: None) -> AsyncIterator[AzureContainerAppsSandboxBackend]:
        backend = AzureContainerAppsSandboxBackend()
        try:
            await backend.get_sandbox()
            yield backend
        finally:
            await _delete_and_close(backend)

    # The suite never deletes what `fresh_backend` creates, and uses it for its destructive rules too, so each sandbox
    # is deleted here.
    @pytest.fixture
    async def fresh_backend(self) -> AsyncIterator[Callable[[], WorkspaceBackend]]:
        # Every sandbox gets its cleanup even if deleting another one fails.
        async with AsyncExitStack() as cleanups:

            def create() -> WorkspaceBackend:
                backend = AzureContainerAppsSandboxBackend()
                cleanups.push_async_callback(_delete_and_close, backend)
                return backend

            yield create

    # The suite drops the backends it attaches; each opened its own client, which is closed here.
    @pytest.fixture
    async def attach_backend(self) -> AsyncIterator[Callable[[WorkspaceRef], WorkspaceBackend]]:
        async with AsyncExitStack() as closes:

            def attach(ref: WorkspaceRef) -> WorkspaceBackend:
                backend = AzureContainerAppsSandboxBackend(ref=ref)
                closes.push_async_callback(backend.aclose)
                return backend

            yield attach

    @pytest.fixture
    def destroy_environment(self) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        return _destroy

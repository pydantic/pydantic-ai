"""Pydantic AI's workspace backend conformance suite, run against `InstaboxSandboxBackend`.

`TestFakeInstaboxSandboxBackend` runs on POSIX hosts over `FakeInstabox`, where commands execute
in a temporary host directory. `TestLiveInstaboxSandboxBackend` runs the same rules against a real
InstaBox sandbox and is gated like `test_instabox_live.py`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

import pytest

from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite
from pydantic_ai_harness.instabox_sandbox import InstaboxSandbox, InstaboxSandboxBackend

from .fake_instabox import FakeInstabox


async def _delete(backend: WorkspaceBackend) -> None:
    assert isinstance(backend, InstaboxSandboxBackend) and backend.ref is not None
    await InstaboxSandbox().destroy(backend.ref)


@pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')
class TestFakeInstaboxSandboxBackend(WorkspaceBackendSuite):
    @pytest.fixture
    def backend(self, fake_instabox: FakeInstabox, tmp_path: Path) -> InstaboxSandboxBackend:
        fake_instabox.host_root = tmp_path.resolve()
        return InstaboxSandboxBackend()

    @pytest.fixture
    def fresh_backend(self, fake_instabox: FakeInstabox, tmp_path: Path) -> Callable[[], WorkspaceBackend]:
        fake_instabox.host_root = tmp_path.resolve()
        return InstaboxSandboxBackend

    @pytest.fixture
    def attach_backend(self) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        return lambda ref: InstaboxSandboxBackend(ref=ref)

    @pytest.fixture
    def destroy_environment(self) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        return _delete


@pytest.mark.instabox_live
class TestLiveInstaboxSandboxBackend(WorkspaceBackendSuite):  # pragma: lax no cover
    @pytest.fixture
    def filesystem_honors_shell_permissions(self) -> bool:
        # InstaBox's `GET /v1/machines/{id}/files/content` reads via sudo when available.
        return False

    @pytest.fixture(scope='class')
    @classmethod
    async def backend(cls) -> AsyncIterator[InstaboxSandboxBackend]:
        backend = InstaboxSandboxBackend(delete_after_seconds=900)
        try:
            await backend.get_sandbox()
            yield backend
        finally:
            try:
                if backend.ref is not None:
                    await InstaboxSandbox().destroy(backend.ref)
            finally:
                await backend.aclose()

    @pytest.fixture
    async def fresh_backend(self) -> AsyncIterator[Callable[[], WorkspaceBackend]]:
        created: list[InstaboxSandboxBackend] = []

        def create() -> WorkspaceBackend:
            backend = InstaboxSandboxBackend(delete_after_seconds=900)
            created.append(backend)
            return backend

        yield create
        for backend in created:
            try:
                if backend.ref is not None:
                    await InstaboxSandbox().destroy(backend.ref)
            finally:
                await backend.aclose()

    @pytest.fixture
    async def attach_backend(self) -> AsyncIterator[Callable[[WorkspaceRef], WorkspaceBackend]]:
        attached: list[InstaboxSandboxBackend] = []

        def attach(ref: WorkspaceRef) -> WorkspaceBackend:
            backend = InstaboxSandboxBackend(ref=ref)
            attached.append(backend)
            return backend

        yield attach
        for backend in attached:
            await backend.aclose()

    @pytest.fixture
    def destroy_environment(self) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        return _delete

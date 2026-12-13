"""Conformance for BeadSandbox through the shared E2B SDK seam."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite
from pydantic_ai_harness.bead_sandbox import BeadSandbox, BeadSandboxBackend, _backend as bead_backend

from .fake_e2b import FakeE2B


async def test_requires_bead_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('BEAD_API_KEY', raising=False)
    monkeypatch.setenv('E2B_API_KEY', 'test-e2b-key')
    with pytest.raises(ValueError, match='BEAD_API_KEY'):
        await BeadSandboxBackend().get_sandbox()


async def test_default_client_uses_bead_options(fake_e2b: FakeE2B, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('BEAD_API_KEY', 'test-bead-key')

    def client(**options: str) -> object:
        assert options == {
            'api_key': 'test-bead-key',
            'domain': 'bead.run',
            'api_url': 'https://api.bead.run',
        }
        return fake_e2b.client('bead')

    monkeypatch.setattr(bead_backend.e2b, 'E2B', client)
    backend = BeadSandboxBackend()
    await backend.get_sandbox()
    assert backend.ref is not None and backend.ref.provider == 'bead'
    await BeadSandbox().destroy(backend.ref)


@pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')
class TestFakeBeadSandboxBackend(WorkspaceBackendSuite):
    @pytest.fixture
    def backend(self, fake_e2b: FakeE2B, tmp_path: Path) -> BeadSandboxBackend:
        fake_e2b.host_root = tmp_path.resolve()
        return BeadSandboxBackend(client=fake_e2b.client('bead'))

    @pytest.fixture
    def fresh_backend(self, backend: BeadSandboxBackend, fake_e2b: FakeE2B) -> Callable[[], WorkspaceBackend]:
        return lambda: BeadSandboxBackend(client=fake_e2b.client('bead'))

    @pytest.fixture
    def attach_backend(self, fake_e2b: FakeE2B) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        return BeadSandbox(client=fake_e2b.client('bead')).backend

    @pytest.fixture
    def destroy_environment(self, fake_e2b: FakeE2B) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        async def destroy(backend: WorkspaceBackend) -> None:
            assert backend.ref is not None
            await BeadSandbox(client=fake_e2b.client('bead')).destroy(backend.ref)

        return destroy


@pytest.mark.bead_live
@pytest.mark.skipif(
    os.getenv('PYDANTIC_AI_HARNESS_BEAD_LIVE') != '1' or not os.getenv('BEAD_API_KEY'),
    reason='requires PYDANTIC_AI_HARNESS_BEAD_LIVE=1 and BEAD_API_KEY',
)
async def test_live_create_attach_execute_and_destroy() -> None:
    capability = BeadSandbox(sandbox_timeout=120)
    backend = BeadSandboxBackend(sandbox_timeout=120)
    sandbox = await backend.get_sandbox()
    assert backend.ref is not None
    try:
        assert backend.ref.provider == 'bead'
        await backend.write_bytes('/tmp/bead-provider.txt', b'workspace')
        attached = capability.backend(backend.ref)
        assert await attached.read_bytes('/tmp/bead-provider.txt') == b'workspace'
        assert (await attached.run(['cat', '/tmp/bead-provider.txt'])).stdout.strip() == 'workspace'
    finally:
        await capability.destroy(backend.ref)
        assert not await sandbox.is_running()

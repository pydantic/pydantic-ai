"""Pydantic AI's workspace backend conformance suite, run against `Agent37SandboxBackend`.

The fake runs commands locally through MockTransport: a cassette cannot exercise process cancellation.
`TestLiveAgent37SandboxBackend` runs against real Agent37 instances, gated in `conftest.py`.
Run it with `PYDANTIC_AI_HARNESS_AGENT37_LIVE=1 uv run --all-packages pytest -m agent37_live tests/harness/agent37_sandbox/`.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path

import httpx2
import pytest

from pydantic_ai.workspaces import CommandResult, LocalWorkspaceBackend, Workspace, WorkspaceBackend, WorkspaceRef
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite
from pydantic_ai_harness import Agent37Sandbox, Agent37SandboxBackend

from .test_agent37_sandbox import JSON_OBJECT, Agent37Wire, exec_result


@pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')
@pytest.mark.subprocess(reason='Exec runs the shipped Python supervisor and its children in a temporary directory')
class TestFakeAgent37SandboxBackend(WorkspaceBackendSuite):
    @pytest.mark.skip(reason='Over 300 host interpreters for shell paging; the live tier runs this rule.')
    async def test_large_file_round_trip(self, backend: WorkspaceBackend) -> None: ...

    @pytest.fixture
    async def sandbox(self, tmp_path: Path) -> AsyncIterator[Agent37Sandbox[None]]:
        root = tmp_path.resolve() / 'instance'
        wire = Agent37Wire()
        local = Workspace(LocalWorkspaceBackend(tmp_path))
        pending: list[asyncio.Task[CommandResult]] = []

        async def serve(request: httpx2.Request) -> httpx2.Response:
            response = await wire.handle(request)
            if request.method == 'DELETE':
                await asyncio.to_thread(shutil.rmtree, root)
            if request.url.host != 'sandbox.agent37.app':
                return response
            # Cancelling an HTTP request doesn't kill the supervisor. The backend sends a separate stop.
            command = JSON_OBJECT.validate_json(request.content)['command']
            assert isinstance(command, str)
            task = asyncio.create_task(local.run(command, shell=True, timeout=10))
            pending.append(task)
            result = await asyncio.shield(task)
            if wire.instance is None:
                return httpx2.Response(404)
            return exec_result(result.stdout, result.stderr, result.exit_code)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(serve)) as client:
            yield Agent37Sandbox(api_key='control-secret', http_client=client, working_dir=str(root))
            await asyncio.gather(*pending)

    @pytest.fixture
    def backend(self, sandbox: Agent37Sandbox[None]) -> Agent37SandboxBackend:
        return sandbox.backend()

    @pytest.fixture
    def fresh_backend(self, sandbox: Agent37Sandbox[None]) -> Callable[[], WorkspaceBackend]:
        return sandbox.backend

    @pytest.fixture
    def attach_backend(self, sandbox: Agent37Sandbox[None]) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        return sandbox.backend

    @pytest.fixture
    def destroy_environment(self, sandbox: Agent37Sandbox[None]) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        async def destroy(backend: WorkspaceBackend) -> None:
            assert backend.ref is not None
            await sandbox.destroy(backend.ref)

        return destroy


# Agent37's minimum auto-delete, so an instance a failed teardown leaves behind is gone within the hour.
_AUTO_DELETE_SECONDS = 3600


def _new() -> Agent37SandboxBackend:  # pragma: no cover - live tier only
    return Agent37SandboxBackend(
        metadata={'purpose': 'pydantic-ai-conformance'}, auto_delete_seconds=_AUTO_DELETE_SECONDS
    )


async def _destroy(backend: WorkspaceBackend) -> None:  # pragma: no cover - live tier only
    if backend.ref is not None:
        await Agent37Sandbox().destroy(backend.ref)


# The live tier runs without coverage; in CI only its gate runs, to skip it.
@pytest.mark.agent37_live
class TestLiveAgent37SandboxBackend(WorkspaceBackendSuite):  # pragma: lax no cover
    # Class-scoped so the rules share one instance. Each request opens its own HTTP client, so the backend
    # outlives each test's event loop, and the teardown deletes the instance on a loop of its own.
    @pytest.fixture(scope='class')
    @classmethod
    def backend(cls) -> Iterator[Agent37SandboxBackend]:
        backend = _new()
        yield backend
        asyncio.run(_destroy(backend))

    # The suite never deletes what `fresh_backend` creates and uses it for its destructive rules too,
    # so each instance is deleted here; deleting one twice is a no-op.
    @pytest.fixture
    async def fresh_backend(self) -> AsyncIterator[Callable[[], WorkspaceBackend]]:
        created: list[Agent37SandboxBackend] = []

        def create() -> WorkspaceBackend:
            backend = _new()
            created.append(backend)
            return backend

        yield create
        for backend in created:
            await _destroy(backend)

    @pytest.fixture
    def attach_backend(self) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        return lambda ref: Agent37SandboxBackend(ref=ref)

    @pytest.fixture
    def destroy_environment(self) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        return _destroy

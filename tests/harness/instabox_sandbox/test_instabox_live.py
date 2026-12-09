"""Integration smoke tests that require a real InstaBox sandbox.

Gating:
  * `instabox_live` marker separates this tier from fake-backed tests.
  * skipped unless `PYDANTIC_AI_HARNESS_INSTABOX_LIVE=1` and `INSTABOX_API_KEY` are set.
  * fails instead of skipping when `INSTABOX_REQUIRE_LIVE=1`.

Run locally:
`PYDANTIC_AI_HARNESS_INSTABOX_LIVE=1 uv run pytest -m instabox_live tests/harness/instabox_sandbox/`
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager

import instabox
import pytest

from pydantic_ai.workspaces import Workspace, WorkspaceTimeoutError, WorkspaceUnavailableError
from pydantic_ai_harness.instabox_sandbox import InstaboxSandbox, InstaboxSandboxBackend

pytestmark = pytest.mark.instabox_live


@pytest.fixture
def client() -> Iterator[instabox.Client]:
    client = instabox.Client()
    try:
        yield client
    finally:
        client.close()


@asynccontextmanager
async def _owned(
    client: instabox.Client,
    working_dir: str | None = None,
) -> AsyncGenerator[InstaboxSandboxBackend]:
    backend = InstaboxSandboxBackend(client=client, working_dir=working_dir, delete_after_seconds=900)
    try:
        await backend.get_sandbox()
        yield backend
    finally:
        if backend.ref is not None:
            await InstaboxSandbox(client=client).destroy(backend.ref)


async def test_live_command_and_file_round_trip(client: instabox.Client) -> None:
    """Validates real InstaBox sandbox create, command exec, file read/write, reattach, and delete."""
    async with _owned(client) as backend:
        ws = Workspace(backend)
        await ws.write_text('hello.txt', 'hello from instabox\n')
        assert await ws.read_text('hello.txt') == 'hello from instabox\n'
        result = await ws.run(['cat', 'hello.txt'])
        assert (result.exit_code, result.stdout) == (0, 'hello from instabox\n')

        assert backend.ref is not None
        attached = InstaboxSandboxBackend(client=client, ref=backend.ref)
        assert await Workspace(attached).read_text('hello.txt') == 'hello from instabox\n'


async def test_live_command_timeout(client: instabox.Client) -> None:
    """Validates client and server timeout enforcement against a real InstaBox sandbox."""
    async with _owned(client) as backend:
        with pytest.raises(WorkspaceTimeoutError):
            await backend.run(['sleep', '30'], timeout=1.5)


async def test_live_deleted_sandbox_raises_unavailable(client: instabox.Client) -> None:
    """Validates attaching to a deleted InstaBox sandbox raises `WorkspaceUnavailableError`."""
    backend = InstaboxSandboxBackend(client=client, delete_after_seconds=900)
    await backend.get_sandbox()
    ref = backend.ref
    assert ref is not None
    await InstaboxSandbox(client=client).destroy(ref)

    with pytest.raises(WorkspaceUnavailableError):
        await InstaboxSandboxBackend(client=client, ref=ref).working_dir()

"""Pydantic AI's workspace backend conformance suite, run against `BedrockAgentCoreSandboxBackend`.

`TestFakeBedrockAgentCoreSandboxBackend` runs on any POSIX host, over a fake `bedrock-agentcore` client whose
sessions run commands and code on the host. `TestLiveBedrockAgentCoreSandboxBackend` runs the same rules
against a real Code Interpreter session, gated in `conftest.py`. Run it locally with
`PYDANTIC_AI_HARNESS_BEDROCK_AGENTCORE_LIVE=1 uv run pytest -m bedrock_agentcore_live tests/harness/bedrock_agentcore_sandbox/`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest

from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite
from pydantic_ai_harness.bedrock_agentcore_sandbox import BedrockAgentCoreSandbox, BedrockAgentCoreSandboxBackend

from .._startup_spans import StartupSpanCases
from .conftest import LIVE_REGION
from .fake_agentcore import FakeAgentCore


async def _stop(backend: WorkspaceBackend) -> None:
    assert isinstance(backend, BedrockAgentCoreSandboxBackend) and backend.ref is not None
    await BedrockAgentCoreSandbox[None](region_name=LIVE_REGION).destroy(backend.ref)


@pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')
class TestFakeBedrockAgentCoreSandboxBackend(WorkspaceBackendSuite, StartupSpanCases):
    attaching_is_traced = False  # A ref names a running session: nothing is started.

    @pytest.fixture
    def backend(self, fake_agentcore: FakeAgentCore) -> BedrockAgentCoreSandboxBackend:
        return BedrockAgentCoreSandboxBackend()

    @pytest.fixture
    def fresh_backend(self, fake_agentcore: FakeAgentCore) -> Callable[[], WorkspaceBackend]:
        return BedrockAgentCoreSandboxBackend

    @pytest.fixture
    def attach_backend(self) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        return lambda ref: BedrockAgentCoreSandboxBackend(ref=ref)

    @pytest.fixture
    def destroy_environment(self) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        return _stop


@pytest.mark.bedrock_agentcore_live
# The live tier runs without coverage; in CI only its gate fixtures run, to skip it.
class TestLiveBedrockAgentCoreSandboxBackend(WorkspaceBackendSuite):  # pragma: lax no cover
    # Class-scoped so the rules share one session instead of starting one each.
    @pytest.fixture(scope='class')
    @classmethod
    async def backend(cls) -> AsyncIterator[BedrockAgentCoreSandboxBackend]:
        backend = BedrockAgentCoreSandboxBackend(region_name=LIVE_REGION)
        try:
            await backend.working_dir()
            yield backend
        finally:
            if backend.ref is not None:
                await _stop(backend)

    # The suite never stops what `fresh_backend` starts, so each session is stopped here.
    @pytest.fixture
    async def fresh_backend(self) -> AsyncIterator[Callable[[], WorkspaceBackend]]:
        created: list[BedrockAgentCoreSandboxBackend] = []

        def create() -> WorkspaceBackend:
            backend = BedrockAgentCoreSandboxBackend(region_name=LIVE_REGION)
            created.append(backend)
            return backend

        yield create
        for backend in created:
            if backend.ref is not None:
                await _stop(backend)

    @pytest.fixture
    def attach_backend(self) -> Callable[[WorkspaceRef], WorkspaceBackend]:
        return lambda ref: BedrockAgentCoreSandboxBackend(ref=ref, region_name=LIVE_REGION)

    @pytest.fixture
    def destroy_environment(self) -> Callable[[WorkspaceBackend], Awaitable[None]]:
        return _stop

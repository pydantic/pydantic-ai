"""Tests for provider-neutral sandbox lifecycle exports and protocol conformance.

Not VCR tests: these check root package exports and `isinstance` conformance against
`SupportsSandboxStatus` and `SupportsSandboxSleep`, which involve no provider or model request.
"""

from __future__ import annotations

from pydantic_ai_harness import (
    DockerContainer,
    SandboxProvider,
    SandboxState,
    SupportsSandboxSleep,
    SupportsSandboxStatus,
)


def test_root_package_exports_sandbox_lifecycle_protocols() -> None:
    import pydantic_ai_harness

    assert pydantic_ai_harness.SandboxProvider is SandboxProvider
    assert pydantic_ai_harness.SandboxState is SandboxState
    assert pydantic_ai_harness.SupportsSandboxStatus is SupportsSandboxStatus
    assert pydantic_ai_harness.SupportsSandboxSleep is SupportsSandboxSleep
    assert {'SandboxProvider', 'SandboxState', 'SupportsSandboxStatus', 'SupportsSandboxSleep'} <= set(
        pydantic_ai_harness.__all__
    )


def test_docker_container_conforms_to_optional_lifecycle_protocols() -> None:
    provider = DockerContainer()
    assert isinstance(provider, SupportsSandboxStatus)
    assert isinstance(provider, SupportsSandboxSleep)

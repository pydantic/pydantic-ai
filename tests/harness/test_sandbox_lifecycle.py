"""Tests for provider-neutral sandbox lifecycle protocols and harness non-retryable error preservation."""

from __future__ import annotations

import pytest

from pydantic_ai.durable_exec import is_non_retryable
from pydantic_ai.workspaces import (
    WorkspaceAccessError,
    WorkspaceGoneError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness import (
    DockerContainer,
    SandboxProvider,
    SandboxState,
    SupportsSandboxSleep,
    SupportsSandboxStatus,
)
from pydantic_ai_harness._non_retryable import failure_record, journals_failure, rebuild_failure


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


@pytest.mark.parametrize('error_cls', [WorkspaceGoneError, WorkspaceAccessError])
def test_workspace_error_subclasses_remain_unavailable_and_survive_harness_journal(
    error_cls: type[WorkspaceUnavailableError],
) -> None:
    error = error_cls('specific reason')
    assert isinstance(error, WorkspaceUnavailableError)
    assert is_non_retryable(error)

    assert journals_failure(error)
    record = failure_record(error)
    assert record == {'type': error_cls.__name__, 'message': 'specific reason'}
    rebuilt = rebuild_failure(record)
    assert type(rebuilt) is error_cls
    assert str(rebuilt) == 'specific reason'

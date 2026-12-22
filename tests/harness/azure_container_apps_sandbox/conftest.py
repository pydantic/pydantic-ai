"""Shared fixtures for AzureContainerAppsSandbox tests.

The Azure SDK requires Python 3.13, so below that, and in the slim job, nothing here is collected.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest


def _sdk_installed() -> bool:
    try:
        return importlib.util.find_spec('azure.containerapps.sandbox') is not None
    except ModuleNotFoundError:  # pragma: no cover - slim / Python <3.13 jobs without `azure` namespace
        return False


_HAS_SDK = _sdk_installed()
collect_ignore = (
    []
    if _HAS_SDK
    else [
        'fake_azure.py',
        'test_backend.py',
        'test_capability.py',
        'test_conformance.py',
    ]
)

if TYPE_CHECKING or _HAS_SDK:  # pragma: no branch - the SDK-installed and slim jobs take opposite branches
    from .fake_azure import FakeAzure

_LIVE_FLAG = 'PYDANTIC_AI_HARNESS_AZURE_CONTAINER_APPS_LIVE'
_LIFECYCLE_MODULE = 'pydantic_ai_harness.azure_container_apps_sandbox._lifecycle'
_GROUP_VARIABLES = (
    'AZURE_SUBSCRIPTION_ID',
    'AZURE_RESOURCE_GROUP',
    'AZURE_CONTAINERAPPS_SANDBOX_GROUP',
)


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Gate the live tier, before any live fixture can create a sandbox.

    It runs only with `PYDANTIC_AI_HARNESS_AZURE_CONTAINER_APPS_LIVE=1` and the sandbox group in the environment
    (`AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, `AZURE_CONTAINERAPPS_SANDBOX_GROUP`, and
    `AZURE_CONTAINERAPPS_SANDBOX_REGION` or `AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT`), signed in for
    `DefaultAzureCredential`. Otherwise it skips, unless `AZURE_CONTAINER_APPS_REQUIRE_LIVE=1`, where it fails instead.
    """
    if item.get_closest_marker('azure_container_apps_live') is None:
        return
    configured = all(os.getenv(name) for name in _GROUP_VARIABLES) and (
        os.getenv('AZURE_CONTAINERAPPS_SANDBOX_REGION') or os.getenv('AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT')
    )
    if os.getenv(_LIVE_FLAG) == '1' and configured:  # pragma: no cover - live job
        return
    reason = f'requires {_LIVE_FLAG}=1 and a sandbox group in the environment'
    if os.getenv('AZURE_CONTAINER_APPS_REQUIRE_LIVE') == '1':  # pragma: no cover - live job
        pytest.fail(f'AZURE_CONTAINER_APPS_REQUIRE_LIVE=1 but the live tier cannot run: it {reason}.')
    pytest.skip(reason)


if _HAS_SDK:  # pragma: no branch - the fixture cannot be defined without its SDK-backed fake

    @pytest.fixture
    def fake_azure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeAzure]:
        """A fake sandbox group the backend reaches whether or not it is given a client.

        A backend without `client=` builds its own from the environment, so the environment names a group and the
        SDK's client and credential classes are replaced by the fake's.
        """
        # Resolved, so the working directory `pwd -P` reports matches it where the temp dir is behind a symlink.
        fake = FakeAzure(root=tmp_path.resolve())
        for name, value in {
            'AZURE_SUBSCRIPTION_ID': 'subscription',
            'AZURE_RESOURCE_GROUP': 'group',
            'AZURE_CONTAINERAPPS_SANDBOX_GROUP': 'sandboxes',
            'AZURE_CONTAINERAPPS_SANDBOX_REGION': 'westeurope',
        }.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv('AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT', raising=False)
        monkeypatch.setattr(f'{_LIFECYCLE_MODULE}.SandboxGroupClient', fake.group_factory)
        monkeypatch.setattr(f'{_LIFECYCLE_MODULE}.DefaultAzureCredential', fake.credential_factory)
        yield fake

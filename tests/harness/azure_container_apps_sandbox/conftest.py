"""Shared fixtures for AzureContainerAppsSandbox tests.

The Azure SDK requires Python 3.13, so below that, and in the slim job, nothing here is collected.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import pytest


def _sdk_installed() -> bool:
    try:
        return importlib.util.find_spec('azure.containerapps.sandbox') is not None
    # Slim and Python <3.13 jobs lack the `azure` namespace package.
    except ModuleNotFoundError:  # pragma: lax no cover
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

# The SDK-installed and slim jobs take opposite branches.
if TYPE_CHECKING or _HAS_SDK:  # pragma: no branch
    from .fake_azure import FakeAzure

_LIVE_FLAG = 'PYDANTIC_AI_HARNESS_AZURE_CONTAINER_APPS_LIVE'
_LIFECYCLE_MODULE = 'pydantic_ai_harness.azure_container_apps_sandbox._lifecycle'
_COMMANDS_MODULE = 'pydantic_ai_harness.azure_container_apps_sandbox._commands'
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
    # Only taken when the opt-in live job runs with Azure credentials.
    if os.getenv(_LIVE_FLAG) == '1' and configured:  # pragma: lax no cover
        return
    reason = f'requires {_LIVE_FLAG}=1 and a sandbox group in the environment'
    # Only taken when the live job requires credentials to be configured.
    if os.getenv('AZURE_CONTAINER_APPS_REQUIRE_LIVE') == '1':  # pragma: lax no cover
        pytest.fail(f'AZURE_CONTAINER_APPS_REQUIRE_LIVE=1 but the live tier cannot run: it {reason}.')
    pytest.skip(reason)


def _reject_real_azure(*args: object, **kwargs: object) -> NoReturn:
    # Tripwire only hit if a unit test forgets `fake_azure` and tries to reach Azure.
    raise AssertionError(  # pragma: no cover
        'An azure_container_apps_sandbox unit test touched the real Azure SDK. '
        'Use the `fake_azure` fixture, or mark the test `azure_container_apps_live`.'
    )


# The fixtures below require the optional Azure SDK and its fake.
if _HAS_SDK:  # pragma: no branch

    @pytest.fixture(autouse=True)
    def _no_real_azure(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        """Poison the real Azure SDK constructors for every test except the opt-in live tier."""
        # The live tier runs without coverage.
        if 'azure_container_apps_live' in request.keywords:  # pragma: lax no cover
            yield
            return
        monkeypatch.setattr(f'{_LIFECYCLE_MODULE}.SandboxGroupClient', _reject_real_azure)
        monkeypatch.setattr(f'{_LIFECYCLE_MODULE}.DefaultAzureCredential', _reject_real_azure)
        yield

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
        # Keep poll and retry delays fast under the fake so tests do not sit on real timers.
        monkeypatch.setattr(f'{_LIFECYCLE_MODULE}._STATE_POLL_INTERVAL', 0.01)
        monkeypatch.setattr(f'{_COMMANDS_MODULE}._WAIT_RETRY_DELAY', 0.0)
        yield fake

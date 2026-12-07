"""Shared fixtures for InstaboxSandbox tests."""

from __future__ import annotations

import importlib.util
import os
import types
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

_HAS_INSTABOX = importlib.util.find_spec('instabox') is not None
collect_ignore = (
    []
    if _HAS_INSTABOX
    else [
        'test_backend.py',
        'test_conformance.py',
        'test_instabox_live.py',
        'test_instabox_sandbox.py',
    ]
)

if TYPE_CHECKING or _HAS_INSTABOX:  # pragma: no branch
    import instabox

    from .fake_instabox import FakeInstabox


def _live_tier_enabled() -> bool:
    return os.getenv('PYDANTIC_AI_HARNESS_INSTABOX_LIVE') == '1' and bool(os.getenv('INSTABOX_API_KEY'))


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Gate the live tier before any live fixture can create a sandbox."""
    if item.get_closest_marker('instabox_live') is None:
        return
    if _live_tier_enabled():  # pragma: no cover - live tier
        return
    reason = 'requires PYDANTIC_AI_HARNESS_INSTABOX_LIVE=1 and a non-empty INSTABOX_API_KEY'
    if os.getenv('INSTABOX_REQUIRE_LIVE') == '1':  # pragma: no cover - live tier
        pytest.fail(f'INSTABOX_REQUIRE_LIVE=1 but the live tier cannot run: it {reason}.')
    pytest.skip(reason)


class _PoisonedInstabox(types.ModuleType):
    """An `instabox` stand-in that fails loudly if a unit test forgets the `fake_instabox` fixture."""

    def __getattr__(self, name: str) -> object:  # pragma: no cover - tripwire
        raise AssertionError(
            'An instabox_sandbox unit test touched the real `instabox` package. '
            'Use the `fake_instabox` fixture, or mark the test `instabox_live`.'
        )


@pytest.fixture(autouse=True)
def _no_real_instabox(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Poison `instabox` for every test here except the opt-in live tier."""
    if 'instabox_live' in request.keywords:  # pragma: no cover - live tier
        yield
        return
    monkeypatch.setattr('pydantic_ai_harness.instabox_sandbox._backend.instabox', _PoisonedInstabox('instabox'))
    yield


if _HAS_INSTABOX:  # pragma: no branch

    @pytest.fixture
    async def fake_instabox(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeInstabox]:
        """Swap `instabox.Client` for the fake while keeping real SDK error and record classes."""
        fake = FakeInstabox()
        monkeypatch.setattr('pydantic_ai_harness.instabox_sandbox._backend.instabox', instabox)
        monkeypatch.setattr(instabox, 'Client', fake.client)
        yield fake
        fake.reap()

    @pytest.fixture
    def host(fake_instabox: FakeInstabox, tmp_path: Path) -> FakeInstabox:
        """The fake with its sandboxes running commands in a temporary host directory."""
        fake_instabox.host_root = tmp_path.resolve()
        return fake_instabox

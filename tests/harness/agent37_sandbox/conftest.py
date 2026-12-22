"""The gate for the Agent37 live tier."""

from __future__ import annotations

import os

import pytest


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Gate the live tier, before any live fixture can create a paid instance.

    It runs only with `PYDANTIC_AI_HARNESS_AGENT37_LIVE=1` and a non-empty `AGENT37_API_KEY`. Otherwise it
    skips, unless `AGENT37_REQUIRE_LIVE=1`, where a missing key fails instead: a live job that tested
    nothing must not pass as a silent skip.
    """
    if item.get_closest_marker('agent37_live') is None:
        return
    if os.getenv('PYDANTIC_AI_HARNESS_AGENT37_LIVE') == '1' and os.getenv('AGENT37_API_KEY'):  # pragma: no cover
        return
    reason = 'requires PYDANTIC_AI_HARNESS_AGENT37_LIVE=1 and a non-empty AGENT37_API_KEY'
    if os.getenv('AGENT37_REQUIRE_LIVE') == '1':  # pragma: no cover - live job
        pytest.fail(f'AGENT37_REQUIRE_LIVE=1 but the live tier cannot run: it {reason}.')
    pytest.skip(reason)

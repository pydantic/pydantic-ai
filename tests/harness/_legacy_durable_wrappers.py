"""Wrap an agent in one of the deprecated durable wrapper agents, which refuse some capabilities at construction.

The wrappers add no durability capability to refuse a capability whose `durable_unsupported_reason` says it can't run
durably, so each wrapper refuses such a capability itself (#14259).
"""

from __future__ import annotations

import warnings
from typing import Literal, TypeAlias

import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import PydanticAIDeprecationWarning

__all__ = ('LEGACY_DURABLE_WRAPPERS', 'LEGACY_WRAPPER_NOUNS', 'LegacyDurableWrapper', 'wrap_in_legacy_durable_agent')

LegacyDurableWrapper: TypeAlias = Literal['TemporalAgent', 'DBOSAgent', 'PrefectAgent']

LEGACY_DURABLE_WRAPPERS: tuple[LegacyDurableWrapper, ...] = ('TemporalAgent', 'DBOSAgent', 'PrefectAgent')

LEGACY_WRAPPER_NOUNS: dict[LegacyDurableWrapper, tuple[str, str, str]] = {
    'TemporalAgent': ('Temporal', 'activity', 'workflow'),
    'DBOSAgent': ('DBOS', 'step', 'workflow'),
    'PrefectAgent': ('Prefect', 'task', 'flow'),
}
"""Each wrapper's engine name, durable unit noun and durable container noun, as its refusals word them."""


def wrap_in_legacy_durable_agent(wrapper: LegacyDurableWrapper, agent: Agent[None, str]) -> None:
    """Wrap `agent` in `wrapper`, skipping the test when the engine's optional extra is not installed."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PydanticAIDeprecationWarning)
        if wrapper == 'TemporalAgent':
            pytest.importorskip('temporalio')
            from pydantic_ai.durable_exec.temporal import TemporalAgent  # pyright: ignore[reportDeprecated]

            TemporalAgent(agent)  # pyright: ignore[reportDeprecated]
        elif wrapper == 'DBOSAgent':
            pytest.importorskip('dbos')
            from pydantic_ai.durable_exec.dbos import DBOSAgent  # pyright: ignore[reportDeprecated]

            DBOSAgent(agent)  # pyright: ignore[reportDeprecated]
        else:
            pytest.importorskip('prefect')
            from pydantic_ai.durable_exec.prefect import PrefectAgent  # pyright: ignore[reportDeprecated]

            PrefectAgent(agent)  # pyright: ignore[reportDeprecated]

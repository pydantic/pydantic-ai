"""The compatibility matrix: plugins another plugin already includes, so the two never run together."""

from collections.abc import Mapping, Sequence

from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    ProcessHistory,
    WrapperCapability,
)
from pydantic_ai_harness.ask_user import AskUser
from pydantic_ai_harness.compaction import (
    FallbackCompaction,
    RelevanceCompaction,
    ResetCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
)
from pydantic_ai_harness.sub_agents import SubAgents
from pydantic_ai_pax.plugins import DepsT

Binds = type[object] | tuple[type[object], ...]
"""The capability class, or any of several, a plugin must bind to include another; an `isinstance` target."""

AGENT_OWNER = 'the agent'
"""Value of `PluginEntry.included_in` when the supplied agent's own capabilities already provide a plugin."""
COMPACTION_FACTORY = 'pydantic_ai_pax.builtin_plugins.compaction'

HISTORY_COMPACTION: tuple[type[object], ...] = (
    FallbackCompaction,
    SummarizingCompaction,
    SlidingWindowCompaction,
    TieredCompaction,
    RelevanceCompaction,
    ResetCompaction,
)
"""Harness strategies that rewrite history the way the `compaction` plugin's chain does.

`ClearToolResults`, which `Coder` binds, is not one: it only empties old tool results and works
before the chain, so `coder` and `compaction` run together.
"""

INCLUDED: Mapping[str, Mapping[str, Binds]] = {
    'pydantic_ai_pax.builtin_plugins.coder': {
        COMPACTION_FACTORY: HISTORY_COMPACTION,
        'pydantic_ai_harness.sub_agents:SubAgents': SubAgents,
    },
    # `web` answers questions in the browser and the terminal at once while its `ask_user` setting is on.
    'pydantic_ai_pax.builtin_plugins.web': {'pydantic_ai_pax.builtin_plugins.ask_user_menu': AskUser},
}
"""Factory of a plugin, to the factories of the plugins it already provides.

Each included factory names the capability classes the plugin must bind for that to hold:
`coder` binds `SubAgents` only with `sub_agents` on, so with it off a separate `SubAgents` stays
available, and it binds no history compaction, so `compaction` runs alongside it. While a plugin
includes another, the included one stays off and `/plugins` greys it out, so a second chain is
never registered. Keyed by factory, not id, so a user's own id for the same plugin, or a row saved
from the former harness catalog, matches too.
"""


def included_by(factory: str, includes: Mapping[str, frozenset[str]]) -> str | None:
    """The name of a loaded plugin that includes `factory`, given loaded plugin names to the factories each includes."""
    return next((name for name, included in includes.items() if factory in included), None)


def _has_history_compaction(capability: AbstractCapability[DepsT]) -> bool:
    """Whether `capability` binds history compaction, `ProcessHistory`, or a custom `compact_history` hook."""
    if isinstance(capability, (*HISTORY_COMPACTION, ProcessHistory)):
        return True
    if isinstance(capability, WrapperCapability):
        return _has_history_compaction(capability.wrapped)
    if isinstance(capability, CombinedCapability):
        return any(_has_history_compaction(part) for part in capability.capabilities)
    if type(capability).compact_history is not AbstractCapability.compact_history:
        return True
    parts: list[AbstractCapability[DepsT]] = []
    capability.apply(parts.append)
    return any(part is not capability and _has_history_compaction(part) for part in parts)


def agent_included(capabilities: Sequence[AgentCapability[DepsT]]) -> frozenset[str]:
    """Plugin factories the supplied agent's own `capabilities` already provide, so loading them would double up."""
    bound: list[AbstractCapability[DepsT]] = [cap for cap in capabilities if isinstance(cap, AbstractCapability)]
    if any(_has_history_compaction(cap) for cap in bound):
        return frozenset({COMPACTION_FACTORY})
    return frozenset()


def agent_skip_notice(name: str) -> str:
    """Notice printed when a requested plugin is skipped because the agent already provides history compaction."""
    return f'Skipped plugin {name}: the agent already provides history compaction.'

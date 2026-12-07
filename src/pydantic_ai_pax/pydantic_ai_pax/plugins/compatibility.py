"""The compatibility matrix: plugins another plugin already includes, so the two never run together."""

from collections.abc import Iterator, Mapping, Sequence

from pydantic_ai.capabilities import AbstractCapability, AgentCapability, WrapperCapability
from pydantic_ai_harness.ask_user import AskUser
from pydantic_ai_harness.compaction import (
    FallbackCompaction,
    RelevanceCompaction,
    ResetCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
)
from pydantic_ai_harness.require_verification import RequireVerification
from pydantic_ai_harness.sub_agents import SubAgents
from pydantic_ai_harness.warn_on_cache_busts import WarnOnCacheBusts
from pydantic_ai_pax.plugins import DepsT

Binds = type[object] | tuple[type[object], ...]
"""The capability class, or any of several, a plugin must bind to include another; an `isinstance` target."""

AGENT_OWNER = 'the agent'
"""Value of `PluginEntry.included_in` when the supplied agent's own capabilities already provide a plugin."""

HISTORY_COMPACTION: tuple[type[object], ...] = (
    FallbackCompaction,
    SummarizingCompaction,
    SlidingWindowCompaction,
    TieredCompaction,
)
"""Harness strategies that rewrite history the way the `compaction` plugin's chain does.

`ClearToolResults`, which `Coder` binds, is not one: it only empties old tool results and works
before the chain, so `coder` and `compaction` run together.
"""

INCLUDED: Mapping[str, Mapping[str, Binds]] = {
    'pydantic_ai_pax.builtin_plugins.coder': {
        'pydantic_ai_pax.builtin_plugins.compaction': HISTORY_COMPACTION,
        'pydantic_ai_harness.sub_agents:SubAgents': SubAgents,
        'pydantic_ai_harness.require_verification:RequireVerification': RequireVerification,
        'pydantic_ai_harness:RequireVerification': RequireVerification,
        'pydantic_ai_harness.warn_on_cache_busts:WarnOnCacheBusts': WarnOnCacheBusts,
        'pydantic_ai_harness:WarnOnCacheBusts': WarnOnCacheBusts,
    },
    # `web` answers questions in the browser and the terminal at once while its `ask_user` setting is on.
    'pydantic_ai_pax.builtin_plugins.web': {'pydantic_ai_pax.builtin_plugins.ask_user_menu': AskUser},
}
"""Factory of a plugin, to the factories of the plugins it already provides.

Each included factory names the capability classes the plugin must bind for that to hold:
`coder` binds `SubAgents` only with `sub_agents` on and `RequireVerification` only with
`require_verification` on, so with either off a separate plugin stays available, and it binds no
history compaction, so `compaction` runs alongside it. While a plugin includes another, the
included one stays off and `/plugins` greys it out, so a second chain is never registered. Keyed
by factory, not id, so a user's own id for the same plugin, or a row saved from the former harness
catalog, matches too.
"""

AGENT_INCLUDED: Mapping[str, Binds] = {
    'pydantic_ai_pax.builtin_plugins.compaction': (*HISTORY_COMPACTION, RelevanceCompaction, ResetCompaction),
}
"""Factory of a plugin a supplied agent already provides, to the capability classes the agent must bind."""


def included_by(factory: str, includes: Mapping[str, frozenset[str]]) -> str | None:
    """The name of a loaded plugin that includes `factory`, given loaded plugin names to the factories each includes."""
    return next((name for name, included in includes.items() if factory in included), None)


HOOKS = frozenset(
    name
    for name in dir(AbstractCapability)
    if name.startswith(('before_', 'after_', 'wrap_', 'on_', 'prepare_', 'handle_', 'get_wrapper_'))
    or name in ('process_history', 'compact_history')
)
"""The `AbstractCapability` methods that see or change a run as it goes: requests, tool calls, output, events."""


def parts(capability: AbstractCapability[DepsT]) -> Iterator[AbstractCapability[DepsT]]:
    """Every part of `capability`, itself included, each once."""
    pending, seen = [capability], set[int]()
    while pending:
        part = pending.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        yield part
        # `apply` does not descend into a wrapper's lone leaf, so look behind every wrapper too.
        if isinstance(part, WrapperCapability):
            pending.append(part.wrapped)
        part.apply(pending.append)


def binds(capability: AbstractCapability[DepsT], kind: Binds) -> bool:
    """Whether any part of `capability` is a `kind`."""
    return any(isinstance(part, kind) for part in parts(capability))


def hooks_run(capability: AbstractCapability[DepsT]) -> bool:
    """Whether any part of `capability` overrides a `HOOKS` method; a wrapper counts only for what it changes."""
    return any(
        getattr(type(part), hook)
        is not getattr(WrapperCapability if isinstance(part, WrapperCapability) else AbstractCapability, hook)
        for part in parts(capability)
        for hook in HOOKS
    )


def agent_included(capabilities: Sequence[AgentCapability[DepsT]]) -> frozenset[str]:
    """Plugin factories the supplied agent's own `capabilities` already provide, so loading them would double up."""
    bound: list[AbstractCapability[DepsT]] = [cap for cap in capabilities if isinstance(cap, AbstractCapability)]
    return frozenset(factory for factory, kind in AGENT_INCLUDED.items() if any(binds(cap, kind) for cap in bound))


def agent_skip_notice(name: str) -> str:
    """Notice printed when a requested plugin is skipped because the agent already provides it."""
    return f'Skipped plugin {name}: the agent already provides it.'

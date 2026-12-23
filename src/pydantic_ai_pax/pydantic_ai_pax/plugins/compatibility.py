"""The compatibility matrix: plugins another plugin already includes, so the two never run together."""

from collections.abc import Callable, Iterator, Mapping, Sequence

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
from pydantic_ai_harness.conversation_search import ConversationSearch
from pydantic_ai_harness.freehand import Freehand
from pydantic_ai_harness.peers import Peers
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

`ClearToolResults`, which `Coder` binds, is not one: it only empties old tool results and answers
after the chain, so `coder` and `compaction` run together.
"""

COMPACTION_FACTORY = 'pydantic_ai_pax.builtin_plugins.compaction'
CODER_FACTORY = 'pydantic_ai_pax.builtin_plugins.coder'
FREEHAND_FACTORY = 'pydantic_ai_pax.builtin_plugins.freehand'

INCLUDED: Mapping[str, Mapping[str, Binds]] = {
    FREEHAND_FACTORY: {CODER_FACTORY: Freehand, COMPACTION_FACTORY: Freehand},
    CODER_FACTORY: {
        COMPACTION_FACTORY: HISTORY_COMPACTION,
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

SOLE_CONTEXT: Mapping[str, tuple[Binds, str]] = {FREEHAND_FACTORY: (Freehand, 'purist')}
"""Factory of a plugin, to what it binds and the boolean setting, its mode, under which it includes every other
plugin whose `Plugin.shapes_context` holds. While it is loaded, in any mode, code mode reads off.

A plugin a launch keeps, such as `web` under `pax --web`, is left on, as is any declaration of a factory whose
trusted (built-in, saved, or installed) declaration says it doesn't shape it. A drop-in file or a project's declaration
is not imported to read its class, so otherwise it counts as shaping the context.
"""

AGENT_INCLUDED: Mapping[str, Binds] = {
    COMPACTION_FACTORY: (*HISTORY_COMPACTION, RelevanceCompaction, ResetCompaction),
    'pydantic_ai_pax.builtin_plugins.peers': Peers,
}
"""Factory of a plugin a supplied agent already provides, to the capability classes the agent must bind."""

YIELDS: Mapping[str, Binds] = {
    COMPACTION_FACTORY: ConversationSearch,
}
"""Factory of a plugin, to the capability classes it drops when another loaded plugin factory already binds them.

Used when two plugins still run together and only one optional capability overlaps (for example,
`compaction`'s `search_history` yields to `coder`'s `conversation_search` `ConversationSearch`).
"""


def included_by(factory: str, includes: Mapping[str, frozenset[str]]) -> str | None:
    """The name of a loaded plugin that includes `factory`, given loaded plugin names to the factories each includes."""
    return next((name for name, included in includes.items() if factory in included), None)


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


def _yield_owner(
    factory: str,
    bound: Sequence[tuple[str, str | None, AbstractCapability[DepsT]]],
    agent_yields: frozenset[str] = frozenset(),
) -> str | None:
    kind = YIELDS.get(factory)
    if kind is None:
        return None
    if factory in agent_yields:
        return AGENT_OWNER
    return next(
        (name for name, other_factory, cap in bound if other_factory != factory and binds(cap, kind)),
        None,
    )


def yielded_to(
    factory: str,
    active: Sequence[tuple[str, AgentCapability[DepsT]]],
    factory_of: Callable[[str], str | None],
    *,
    agent_yields: frozenset[str] = frozenset(),
) -> str | None:
    """Name of another loaded plugin (or `the agent`) whose bound capability covers `YIELDS[factory]`, or `None`."""
    bound: list[tuple[str, str | None, AbstractCapability[DepsT]]] = [
        (name, factory_of(name), capability)
        for name, capability in active
        if isinstance(capability, AbstractCapability)
    ]
    return _yield_owner(factory, bound, agent_yields)


def filter_yielded(
    active: Sequence[tuple[str, AgentCapability[DepsT]]],
    factory_of: Callable[[str], str | None],
    *,
    agent_yields: frozenset[str] = frozenset(),
) -> list[tuple[str, AgentCapability[DepsT]]]:
    """Drop capabilities listed in `YIELDS` for a plugin's factory when another plugin factory or the agent binds them."""
    entries: list[tuple[str, str | None, AgentCapability[DepsT], AbstractCapability[DepsT] | None]] = [
        (name, factory_of(name), capability, capability if isinstance(capability, AbstractCapability) else None)
        for name, capability in active
    ]
    bound = [(name, factory, abstract) for name, factory, _, abstract in entries if abstract is not None]
    return [
        (name, capability)
        for name, factory, capability, abstract in entries
        if not (
            factory is not None
            and abstract is not None
            and (kind := YIELDS.get(factory)) is not None
            and isinstance(abstract, kind)
            and _yield_owner(factory, bound, agent_yields) is not None
        )
    ]


def agent_yielded(capabilities: Sequence[AgentCapability[DepsT]]) -> frozenset[str]:
    """Plugin factories whose `YIELDS` capability the supplied agent's own `capabilities` already bind."""
    bound: list[AbstractCapability[DepsT]] = [cap for cap in capabilities if isinstance(cap, AbstractCapability)]
    return frozenset(factory for factory, kind in YIELDS.items() if any(binds(cap, kind) for cap in bound))


def agent_included(capabilities: Sequence[AgentCapability[DepsT]]) -> frozenset[str]:
    """Plugin factories the supplied agent's own `capabilities` already provide, so loading them would double up."""
    bound: list[AbstractCapability[DepsT]] = [cap for cap in capabilities if isinstance(cap, AbstractCapability)]
    return frozenset(factory for factory, kind in AGENT_INCLUDED.items() if any(binds(cap, kind) for cap in bound))


def agent_skip_notice(name: str) -> str:
    """Notice printed when a requested plugin is skipped because the agent already provides it."""
    return f'Skipped plugin {name}: the agent already provides it.'

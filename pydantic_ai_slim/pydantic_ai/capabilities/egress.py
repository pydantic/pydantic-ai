"""Run-scoped network egress: the proxy an agent's outbound fetches go through."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai._egress import coerce_egress_proxy
from pydantic_ai._run_context import AgentDepsT, RunContext
from pydantic_ai.network import EgressProxy, Network

from .abstract import AbstractCapability

__all__ = (
    'Egress',
    'EgressProxy',
)


@dataclass(init=False)
class Egress(AbstractCapability[AgentDepsT]):
    """Routes the run's outbound fetches through an egress proxy.

    What it covers: file downloads (`ImageUrl`, `DocumentUrl`, `AudioUrl`, `VideoUrl`) and a local
    [`WebFetch`][pydantic_ai.capabilities.WebFetch] (`local=True`). What it does not: provider-native web fetch
    and web search, which run on the model provider's servers, requests your application's own code makes, and
    local shell or sandbox workloads, which make their own connections. A launched browser capability raises
    [`UserError`][pydantic_ai.exceptions.UserError] under it, so no browser connects directly by accident. See
    [network egress](../egress.md) for every path.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import Egress

    agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[Egress('http://smokescreen.internal:4750')])
    ```

    A covered request goes to the proxy with the hostname it was written for, so nothing is resolved locally,
    and a refused or unreachable proxy is an error rather than a direct connection. Which destinations are allowed
    is the proxy's to decide, while literal cloud-metadata IP addresses stay blocked here.
    """

    proxy: EgressProxy
    """The proxy every covered request goes through."""

    id: str | None = 'egress'
    """Capability identifier. A later `Egress` with the same `id` replaces an earlier one whole."""

    def __init__(self, proxy: EgressProxy | str, *, id: str | None = 'egress') -> None:
        self.proxy = coerce_egress_proxy(proxy)
        self.id = id

    @classmethod
    def from_spec(
        cls,
        proxy: str,
        *,
        headers: Mapping[str, str] | None = None,
        verify: str | bool = True,
        id: str | None = 'egress',
    ) -> Egress[Any]:
        """Construct the capability from the serializable parts of an [`EgressProxy`][pydantic_ai.capabilities.EgressProxy]."""
        return cls(EgressProxy(proxy, headers=headers, verify=verify), id=id)

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        # One egress route per run: the later configuration replaces the earlier one whole, so a header or a
        # credential stated only on the replaced one never carries over.
        return capabilities[-1]

    def _configure_network(self, ctx: RunContext[AgentDepsT], network: Network) -> Network:
        return replace(network, proxy=self.proxy)

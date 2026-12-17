"""Complete research-agent harness assembled from regular capabilities."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Capability, CombinedCapability, WebFetch, WebSearch
from pydantic_ai.tools import AgentDepsT
from pydantic_ai_harness._warn import HarnessDeprecationWarning, warn_argument_renamed
from pydantic_ai_harness._workspace import RequireWorkspace
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents
from pydantic_ai_harness.tool_output_limits import ToolOutputLimits, WorkspaceOverflowStore
from pydantic_ai_harness.tool_output_limits._store import OverflowStore

DEFAULT_RESEARCHER_INSTRUCTIONS = """\
Search broadly before drawing conclusions.
Read the sources that support each important claim.
Prefer primary and authoritative sources.
Cite every factual claim with a direct source link.
Distinguish sourced facts from your own inference.
"""
"""Default instructions for `Researcher`."""


def _researcher(store: OverflowStore | WorkspaceOverflowStore | None = None) -> SubAgent[AgentDepsT]:
    agent = Agent[AgentDepsT](  # pyright: ignore[reportCallIssue, reportArgumentType]
        name='researcher',
        description='Research a focused sub-question on the web and report back with findings and source links',
        capabilities=[
            WebSearch[AgentDepsT](local=True),
            WebFetch[AgentDepsT](local=True),
            ToolOutputLimits[AgentDepsT](store=store),
        ],
    )
    return SubAgent(agent)


@dataclass(init=False)
class Researcher(CombinedCapability[AgentDepsT]):
    """Web research with search, page fetching, a research delegate, and tool-output limits.

    Oversized tool results are spilled to files in the run's workspace, so a
    run needs one: attach `LocalWorkspace('.')` or a sandbox capability. A run
    without a workspace fails at its start unless `store=` provides a non-workspace
    overflow store such as `LocalFileOverflowStore()`.

    Args:
        instructions: Appended to `DEFAULT_RESEARCHER_INSTRUCTIONS`. `None` is deprecated: it no longer drops the defaults.
        sub_agents: Delegates for `SubAgents`. `None` uses a focused web `researcher`
            delegate; an empty sequence leaves delegation out.
        store: Where oversized tool results are spilled, for `Researcher` and its
            default delegate. `None` uses the run's workspace.
        subagents: Deprecated: renamed to `sub_agents`.
    """

    def __init__(
        self,
        *,
        instructions: str | None = '',
        sub_agents: Sequence[SubAgent[AgentDepsT]] | None = None,
        store: OverflowStore | WorkspaceOverflowStore | None = None,
        subagents: Sequence[SubAgent[AgentDepsT]] | None = None,
    ) -> None:
        if subagents is not None:
            if sub_agents is not None:
                raise TypeError('Pass `sub_agents` only: `subagents` is its deprecated name.')
            warn_argument_renamed('Researcher', 'subagents', 'sub_agents')
            sub_agents = subagents
        # `None` is accepted only to warn; drop this branch and the prefix stripping below when the alias goes.
        if instructions is None:
            warnings.warn(
                '`Researcher(instructions=None)` no longer drops `DEFAULT_RESEARCHER_INSTRUCTIONS`: the defaults are now '
                'always included. To run without them, compose the capabilities yourself, as in the blown-out equivalent '
                'in the `Researcher` docs.',
                HarnessDeprecationWarning,
                stacklevel=2,
            )
        if instructions and instructions.startswith(DEFAULT_RESEARCHER_INSTRUCTIONS):
            warnings.warn(
                '`Researcher` now always includes `DEFAULT_RESEARCHER_INSTRUCTIONS`: pass only your extra text as '
                '`instructions`. Stripping the defaults from the start of `instructions` will stop in a future release.',
                HarnessDeprecationWarning,
                stacklevel=2,
            )
            instructions = instructions.removeprefix(DEFAULT_RESEARCHER_INSTRUCTIONS)
        delegates = [_researcher(store)] if sub_agents is None else sub_agents
        capabilities: list[AbstractCapability[AgentDepsT]] = []
        if store is None or isinstance(store, WorkspaceOverflowStore):
            capabilities.append(RequireWorkspace[AgentDepsT]('Researcher'))
        # The id also names the capability's (empty) function toolset, which durable execution requires.
        capabilities.append(
            Capability[AgentDepsT](
                id='researcher_instructions',
                instructions=[DEFAULT_RESEARCHER_INSTRUCTIONS, *([instructions] if instructions else [])],
            )
        )
        capabilities.extend(
            [
                WebSearch[AgentDepsT](local=True),
                WebFetch[AgentDepsT](local=True),
            ]
        )
        if delegates:
            capabilities.append(SubAgents[AgentDepsT](agents=delegates))
        capabilities.append(ToolOutputLimits[AgentDepsT](store=store))
        super().__init__(capabilities)

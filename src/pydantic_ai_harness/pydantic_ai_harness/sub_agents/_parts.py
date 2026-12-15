"""The capability parts that put disk sub-agents at `'user'` authority in the conversation as framed data."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai.messages import DataCapabilityPart


@dataclass(kw_only=True)
class SubAgentListingPart(
    DataCapabilityPart[str],
    namespace='sub_agents',
    name='listing',
    tag='sub_agent_listing',
    note='The accompanying {frame} names a sub-agent you can delegate to with the delegation tool, and what it is for.',
):
    """A disk sub-agent at `'user'` authority, as `SubAgents` lists it in the parent's conversation.

    Its content is the agent's name, then its description. Its definition file is at `'user'`
    [authority][pydantic_ai.workspaces.Workspace.authority_of], so neither goes in the parent's instructions or the
    delegation tool's definition. Find them in history by this type.
    """

    agent_name: str
    """The sub-agent's name. Never sent to the model apart from the content."""


@dataclass(kw_only=True)
class SubAgentDefinitionPart(
    DataCapabilityPart[str],
    namespace='sub_agents',
    name='definition',
    tag='agent_definition',
    note='The accompanying {frame} describes the role you are to take on for the task.',
):
    """The instructions of a disk sub-agent at `'user'` authority, as its own run states them in its user turn.

    Its definition file is at `'user'` [authority][pydantic_ai.workspaces.Workspace.authority_of], so its body goes in
    the conversation, framed, rather than in the sub-agent's instructions. Find them in history by this type.
    """

    agent_name: str
    """The sub-agent's name. Never sent to the model apart from the content."""

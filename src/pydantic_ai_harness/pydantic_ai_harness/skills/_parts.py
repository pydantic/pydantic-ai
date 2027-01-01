"""The capability parts that put skills at `'user'` authority in the conversation as framed data."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai.messages import CompactionSurvival, DataCapabilityPart


@dataclass(kw_only=True)
class SkillListingPart(
    DataCapabilityPart[str],
    namespace='skills',
    name='listing',
    tag='skill_listing',
    note='The accompanying {frame} names a skill, instructions for a particular task, and what it is for. '
    'Call `load_skill` with its name to read the instructions when it applies.',
):
    """A skill at `'user'` authority, as `Skills` lists it in the conversation.

    Its content is the skill's name, then its description and `when_to_use`, as the catalog shows them. The skill's
    `SKILL.md` is at `'user'` [authority][pydantic_ai.workspaces.Workspace.authority_of].

    Framed data on the user channel, with a note attributing it to the user's file, never in the instructions or a tool
    definition.
    """

    skill: str
    """The skill's name. Never sent to the model apart from the content."""


@dataclass(kw_only=True)
class SkillPart(
    DataCapabilityPart[str],
    namespace='skills',
    name='skill',
    tag='skill',
    note='The accompanying {frame} holds the instructions of a skill you loaded with `load_skill`.',
    compaction_survival=CompactionSurvival(keep_latest_by=('skill',)),
):
    """The instructions of a skill at `'user'` authority, as `load_skill` adds them to the conversation.

    They go in right after the tool's result. The skill's `SKILL.md` is at `'user'`
    [authority][pydantic_ai.workspaces.Workspace.authority_of]. The latest part of each skill is kept across
    compaction, as a skill loaded with `load_capability` stays loaded.

    Framed data on the user channel, with a note attributing it to the user's file, never in the instructions or a tool
    result.
    """

    skill: str
    """The skill's name. Never sent to the model apart from the content."""

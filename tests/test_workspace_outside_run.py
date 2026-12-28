"""Choosing an agent's workspace without a run (`pydantic_ai._workspace_outside_run`).

Unit tests rather than VCR tests: choosing a workspace is local framework behavior that sends no provider request,
so `TestModel` stands in for the model.
"""

from __future__ import annotations

import pytest

from pydantic_ai import Agent, RunContext, UserError
from pydantic_ai._run_context import durable_unit_scope
from pydantic_ai._workspace_outside_run import select_workspace_outside_run
from pydantic_ai.agent.wrapper import WrapperAgent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import Workspace, WorkspaceRef

from .harness._recording_durability import RecordingDurability
from .workspace_fakes import FakeWorkspace, WorkspaceCapability

_REF = WorkspaceRef(provider='fake', id='fake-capability')


def _history(ref: WorkspaceRef | None) -> list[ModelRequest | ModelResponse]:
    return [ModelRequest(parts=[UserPromptPart('go')]), ModelResponse(parts=[TextPart('done')], workspace_ref=ref)]


class _RunHooks(AbstractCapability[None]):
    """Records the run lifecycle it sees: a workspace chosen outside a run must see none of it."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        self.seen.append('for_run')
        return self

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.seen.append('before_run')


class _OutsideAnyWorkflow(RecordingDurability):
    @property
    def in_durable_context(self) -> bool:
        return False


async def test_the_history_names_the_workspace_and_nothing_of_a_run_happens() -> None:
    """The history's latest ref is offered to the capability, as a run offers it, and nothing runs or is created."""
    capability = WorkspaceCapability(FakeWorkspace('capability', ref=_REF))
    hooks = _RunHooks()
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[capability, hooks])

    workspace = await select_workspace_outside_run(agent, message_history=_history(_REF))

    assert workspace is not None
    assert workspace.backend is capability.backend
    assert capability.refs == [_REF]
    assert capability.backend.create_calls == 0
    assert capability.backend.attach_calls == 0
    assert hooks.seen == []

    await agent.run('go', message_history=_history(_REF))
    assert hooks.seen == ['for_run', 'before_run']  # A run calls them, so their absence above means something.


async def test_a_capability_function_supplies_the_workspace_and_sees_what_a_run_gives_it() -> None:
    """A workspace only a capability function supplies is found, and the function sees the caller's `deps` and the
    history's `conversation_id`, as in a run, so one keyed on either picks the workspace the run would."""
    capability = WorkspaceCapability()
    seen: list[tuple[str, str | None]] = []

    def supply(ctx: RunContext[str]) -> AbstractCapability[str]:
        seen.append((ctx.deps, ctx.conversation_id))
        return capability

    agent = Agent(TestModel(), deps_type=str)
    history = [
        ModelRequest(parts=[UserPromptPart('go')], conversation_id='conversation-1'),
        ModelResponse(parts=[TextPart('done')], conversation_id='conversation-1'),
    ]

    workspace = await select_workspace_outside_run(agent, deps='ours', message_history=history, capabilities=[supply])

    assert workspace is not None
    assert workspace.backend is capability.backend
    assert seen == [('ours', 'conversation-1')]

    await agent.run('again', deps='ours', message_history=history, capabilities=[supply])
    assert seen[1] == seen[0]  # What the next run's capability function sees.

    # An explicit ID wins over the history's, as in a run, such as for a fork of this conversation.
    await select_workspace_outside_run(
        agent, deps='ours', message_history=history, capabilities=[supply], conversation_id='fork'
    )
    await agent.run('again', deps='ours', message_history=history, capabilities=[supply], conversation_id='fork')
    assert seen[2:] == [('ours', 'fork'), ('ours', 'fork')]


async def test_an_agent_without_a_workspace_has_none() -> None:
    assert await select_workspace_outside_run(Agent(TestModel()), message_history=_history(None)) is None


class _OwnRuns(WrapperAgent[None, str]):
    """A wrapper with runs of its own, as a durable engine's agent has: what it would run in is its own business."""


async def test_a_plain_wrapper_agent_is_looked_through_and_other_agents_have_none() -> None:
    capability = WorkspaceCapability()
    agent = Agent(TestModel(), capabilities=[capability])

    workspace = await select_workspace_outside_run(WrapperAgent(agent))

    assert workspace is not None and workspace.backend is capability.backend
    assert await select_workspace_outside_run(_OwnRuns(agent)) is None


async def test_outside_a_durable_workflow_the_workspace_is_not_wrapped_and_works() -> None:
    """Under a durability capability, but outside its container: a plain workspace whose calls aren't recorded."""
    durability = _OutsideAnyWorkflow()
    capability = WorkspaceCapability(FakeWorkspace('durable'))
    agent = Agent(TestModel(), name='durable', capabilities=[capability, durability])

    workspace = await select_workspace_outside_run(agent)

    assert type(workspace) is Workspace
    assert (await workspace.run(['true'])).exit_code == 0
    assert durability.calls == []


async def test_inside_a_durable_workflow_it_refuses() -> None:
    """In a durable container a workspace call would have to be a durable unit, so it can't be chosen there."""
    agent = Agent(TestModel(), name='durable', capabilities=[WorkspaceCapability(), RecordingDurability()])

    with pytest.raises(UserError, match="can't be chosen outside a run inside a durable workflow"):
        await select_workspace_outside_run(agent)

    # Inside a durable unit, calls go straight to the workspace, so it can be chosen there.
    with durable_unit_scope():
        assert await select_workspace_outside_run(agent) is not None


async def test_a_run_that_asks_for_a_new_workspace_is_offered_no_ref_from_the_history() -> None:
    """`workspace='new'`, as a run passes it, keeps the history's ref from the capabilities."""
    capability = WorkspaceCapability(FakeWorkspace('capability', ref=_REF))
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[capability])

    workspace = await select_workspace_outside_run(agent, message_history=_history(_REF), workspace='new')

    assert workspace is not None and workspace.backend is capability.backend
    assert capability.refs == [None]

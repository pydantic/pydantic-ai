"""The `authority=` a spec is loaded with: where the spec came from, which caps its text.

Below `'operator'`, the spec's instructions and its capabilities' instructions go out the way a lowered capability's do
(see `test_lowered_instructions.py`): framed data at that authority, never in the application's voice. The default
`'operator'` leaves every existing caller as it was.

These tests run the agent against a `FunctionModel` and read the history it records, not a recording: the claim is
about which channel the text goes out on and the `authority` of the recorded `InstructionDeltaPart`, which a cassette's
request matcher doesn't check. How each model's message mapping sends lowered instructions is pinned once for every
adapter in `test_lowered_instructions.py`; a spec's lowered text takes the same path.
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import (
    CAPABILITY_TYPES,
    AbstractCapability,
    Capability,
    CombinedCapability,
    Instrumentation,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    Authority,
    CapabilityInstructionSource,
    InstructionDeltaPart,
    InstructionId,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextContent,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import RunContext

from ._inline_snapshot import snapshot
from .conftest import try_import

with try_import() as imports_successful:
    import pydantic_handlebars  # noqa: F401  # pyright: ignore[reportUnusedImport]

INLINE = ModelProfile(supports_inline_system_prompts=True)


@dataclass
class SpecNotes(AbstractCapability[None]):
    """A capability a spec names, with instructions of its own."""

    text: str = 'Capability note.'

    @classmethod
    def get_serialization_name(cls) -> str:
        return 'SpecNotes'

    def get_instructions(self) -> str:
        return self.text


SPEC = {
    'instructions': 'Spec instructions.',
    'capabilities': [{'SpecNotes': {'text': 'Capability note.'}}],
}


@dataclass
class Received:
    instructions: list[str | None]
    messages: list[list[ModelMessage]]


def model_and_received() -> tuple[FunctionModel, Received]:
    received = Received([], [])

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.instructions.append(info.instructions)
        received.messages.append(messages)
        return ModelResponse(parts=[TextPart('Done.')])

    return FunctionModel(model_fn, profile=INLINE), received


def statements(messages: list[ModelMessage]) -> list[InstructionDeltaPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]


def last_request_texts(messages: list[ModelMessage]) -> list[str]:
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    return [
        part.content
        if isinstance(part.content, str)
        else ''.join(item.content if isinstance(item, TextContent) else '' for item in part.content)
        for part in request.parts
        if isinstance(part, SystemPromptPart | UserPromptPart)
    ]


@pytest.mark.parametrize('authority', ['none', 'user'])
async def test_below_operator_a_specs_text_is_framed_data_at_its_authority(authority: Authority):
    model, received = model_and_received()
    agent = Agent.from_spec(
        SPEC,
        model=model,
        instructions='Application instructions.',
        custom_capability_types=[SpecNotes],
        authority=authority,
    )
    result = await agent.run('Hi')

    # Only the application's own instructions are in its voice.
    assert received.instructions == ['Application instructions.']
    assert [(s.id, s.content, s.authority) for s in statements(result.all_messages())] == [
        (
            InstructionId(CapabilityInstructionSource(''), name='spec_instructions.agent'),
            'Spec instructions.',
            authority,
        ),
        (InstructionId(CapabilityInstructionSource(''), name='spec_notes'), 'Capability note.', authority),
    ]
    texts = last_request_texts(received.messages[-1])
    assert 'Hi' in texts
    assert '<capability_instructions>Spec instructions.</capability_instructions>' in texts
    assert '<capability_instructions>Capability note.</capability_instructions>' in texts
    request = received.messages[-1][-1]
    assert isinstance(request, ModelRequest)
    # The body of each block is on the user channel, never a system prompt part carrying the spec's text.
    assert not any(
        isinstance(part, SystemPromptPart) and 'Spec instructions.' in str(part.content) for part in request.parts
    )


@pytest.mark.parametrize('authority', [None, 'operator'])
async def test_the_default_authority_keeps_the_spec_in_the_applications_voice(authority: Authority | None):
    model, received = model_and_received()
    if authority is None:
        agent = Agent.from_spec(
            SPEC, model=model, instructions='Application instructions.', custom_capability_types=[SpecNotes]
        )
    else:
        agent = Agent.from_spec(
            SPEC,
            model=model,
            instructions='Application instructions.',
            custom_capability_types=[SpecNotes],
            authority=authority,
        )
    result = await agent.run('Hi')

    assert received.instructions == snapshot(
        [
            """\
Spec instructions.

Application instructions.

Capability note.\
"""
        ]
    )
    assert statements(result.all_messages()) == []


def test_from_file_takes_the_authority(tmp_path: Path):
    path = tmp_path / 'agent.yaml'
    path.write_text('instructions: Spec instructions.\n')
    model, received = model_and_received()

    result = Agent.from_file(path, model=model, authority='none').run_sync('Hi')

    assert received.instructions == [None]
    assert [(s.content, s.authority) for s in statements(result.all_messages())] == [('Spec instructions.', 'none')]


@pytest.mark.skipif(not imports_successful(), reason='pydantic-handlebars not installed')
async def test_a_template_in_a_lowered_specs_instructions_is_literal_text_never_rendered_against_deps():
    """A lower authority's text can't read the run's `deps`: `{{name}}` reaches the model as it was written."""
    model, received = model_and_received()
    agent = Agent.from_spec(
        {'instructions': 'You are helping {{name}}.'}, deps_type=dict[str, str], model=model, authority='none'
    )
    await agent.run('Hi', deps={'name': 'Ada'})

    assert received.instructions == [None]
    texts = last_request_texts(received.messages[-1])
    assert '<capability_instructions>You are helping {{name}}.</capability_instructions>' in texts
    assert 'Ada' not in ''.join(texts)


async def test_a_run_spec_takes_a_spec_authority():
    model, received = model_and_received()
    agent = Agent(model, instructions='Application instructions.', capabilities=[])

    result = await agent.run('Hi', spec={'instructions': 'Spec instructions.'}, spec_authority='none')

    assert received.instructions == ['Application instructions.']
    assert [(s.content, s.authority) for s in statements(result.all_messages())] == [('Spec instructions.', 'none')]

    received.instructions.clear()
    result = await agent.run('Hi', spec={'instructions': 'Spec instructions.'})
    assert received.instructions == ['Application instructions.\n\nSpec instructions.']
    assert statements(result.all_messages()) == []


async def test_an_override_spec_takes_a_spec_authority():
    model, received = model_and_received()
    agent = Agent(model, instructions='Application instructions.')

    with agent.override(spec={'instructions': 'Spec instructions.'}, spec_authority='user'):
        result = await agent.run('Hi')

    assert [(s.content, s.authority) for s in statements(result.all_messages())] == [('Spec instructions.', 'user')]
    assert 'Spec instructions.' not in (received.instructions[0] or '')


@pytest.mark.parametrize('how', ['override', 'run'])
async def test_a_spec_that_names_a_capability_has_it_capped_on_the_override_and_run_paths(
    how: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(CAPABILITY_TYPES, 'SpecNotes', SpecNotes)
    model, received = model_and_received()
    agent = Agent(model, instructions='Application instructions.')
    spec = {'capabilities': [{'SpecNotes': {'text': 'Capability note.'}}]}

    if how == 'override':
        with agent.override(spec=spec, spec_authority='none'):
            result = await agent.run('Hi')
    else:
        result = await agent.run('Hi', spec=spec, spec_authority='none')

    assert received.instructions == ['Application instructions.']
    assert [(s.content, s.authority) for s in statements(result.all_messages())] == [('Capability note.', 'none')]


@dataclass
class RootGuard(AbstractCapability[None]):
    """A capability the agent is configured with, that counts the model requests it sees."""

    requests: int = 0

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.requests += 1
        return request_context


async def test_an_instructions_only_override_spec_keeps_the_agents_own_capabilities():
    model, received = model_and_received()
    guard = RootGuard()
    agent = Agent(model, deps_type=type(None), instructions='Application instructions.', capabilities=[guard])

    with agent.override(spec={'instructions': 'Spec instructions.'}, spec_authority='none'):
        result = await agent.run('Hi')

    assert guard.requests == 1
    assert received.instructions == ['Application instructions.']
    assert [(s.content, s.authority) for s in statements(result.all_messages())] == [('Spec instructions.', 'none')]


async def test_an_instructions_only_run_spec_keeps_the_agents_own_capabilities():
    model, _ = model_and_received()
    guard = RootGuard()
    agent = Agent(model, deps_type=type(None), instructions='Application instructions.', capabilities=[guard])

    result = await agent.run('Hi', spec={'instructions': 'Spec instructions.'}, spec_authority='none')

    assert guard.requests == 1
    assert [(s.content, s.authority) for s in statements(result.all_messages())] == [('Spec instructions.', 'none')]


async def test_a_run_spec_below_operator_keeps_the_instructions_of_an_agent_loaded_below_operator():
    model, received = model_and_received()
    agent = Agent.from_spec({'instructions': 'Agent spec text.'}, model=model, authority='none')

    result = await agent.run('Hi', spec={'instructions': 'Run spec text.'}, spec_authority='user')

    assert received.instructions == [None]
    assert sorted((s.content, s.authority) for s in statements(result.all_messages())) == [
        ('Agent spec text.', 'none'),
        ('Run spec text.', 'user'),
    ]


async def test_an_override_spec_below_operator_keeps_the_instructions_of_an_agent_loaded_below_operator():
    model, _ = model_and_received()
    agent = Agent.from_spec({'instructions': 'Agent spec text.'}, model=model, authority='none')

    with agent.override(spec={'instructions': 'Override spec text.'}, spec_authority='user'):
        result = await agent.run('Hi', spec={'instructions': 'Run spec text.'}, spec_authority='user')

    # An instructions-only override adds to the agent's capabilities, and the run's spec is layered on top.
    assert sorted((s.content, s.authority) for s in statements(result.all_messages())) == [
        ('Agent spec text.', 'none'),
        ('Override spec text.', 'user'),
        ('Run spec text.', 'user'),
    ]


async def test_an_override_with_explicit_capabilities_keeps_the_spec_instructions():
    model, received = model_and_received()
    agent = Agent(model, instructions='Application instructions.')

    with agent.override(capabilities=[], spec={'instructions': 'Spec text.'}, spec_authority='user'):
        result = await agent.run('Hi')

    assert [(s.content, s.authority) for s in statements(result.all_messages())] == [('Spec text.', 'user')]
    assert 'Spec text.' not in (received.instructions[0] or '')


async def test_an_override_spec_with_capabilities_and_instructions_carries_both(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(CAPABILITY_TYPES, 'SpecNotes', SpecNotes)
    model, _ = model_and_received()
    agent = Agent(model)

    with agent.override(spec=SPEC, spec_authority='none'):
        result = await agent.run('Hi')

    assert [(s.content, s.authority) for s in statements(result.all_messages())] == [
        ('Spec instructions.', 'none'),
        ('Capability note.', 'none'),
    ]


async def test_a_spec_instructions_carrier_never_displaces_an_application_capability_with_the_same_name() -> None:
    """The carrier's id is one an application's can't be, so `Capability(id='run_spec')` stays and so does the spec's text."""
    guard_ran: list[bool] = []

    class Guard(Capability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            guard_ran.append(True)

    model, _ = model_and_received()
    agent = Agent(
        model,
        deps_type=type(None),
        capabilities=[Guard(id='run_spec'), Guard(id='agent_spec'), Guard(id='override_spec')],
    )

    result = await agent.run('Hi', spec={'instructions': 'Spec instructions.'}, spec_authority='none')

    assert guard_ran == [True, True, True]
    [spec_statement] = statements(result.all_messages())
    assert (spec_statement.content, spec_statement.authority) == ('Spec instructions.', 'none')


async def test_explicit_override_instructions_leave_out_the_specs_below_operator_carrier():
    """`override(instructions=None, spec=...)` clears the instructions, so the spec's don't come back through the carrier."""
    model, received = model_and_received()
    agent = Agent(model, instructions='Application instructions.')

    with agent.override(instructions=None, spec={'instructions': 'Spec instructions.'}, spec_authority='none'):
        result = await agent.run('Hi')

    assert received.instructions == [None]
    assert statements(result.all_messages()) == []


@dataclass
class SpecPrompter(SpecNotes):
    """A spec capability that also adds a system prompt from its `for_run`, which runs before a wrapper's cap reaches it."""

    @classmethod
    def get_serialization_name(cls) -> str:
        return 'SpecPrompter'

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        ctx.enqueue(SystemPromptPart('Hook note.'))
        return self


async def test_a_capability_nested_in_a_spec_capability_is_capped_too(monkeypatch: pytest.MonkeyPatch):
    """The nested capability's hooks run before the outer one's cap reaches it, so it is capped when it is built."""
    monkeypatch.setitem(CAPABILITY_TYPES, 'SpecPrompter', SpecPrompter)
    model, received = model_and_received()

    agent = Agent.from_spec(
        {'capabilities': [{'PrefixTools': {'prefix': 'p', 'capability': {'SpecPrompter': {}}}}]},
        model=model,
        authority='none',
    )
    with pytest.warns(UserWarning, match='enqueued a bare `SystemPromptPart`'):
        result = await agent.run('Hi')

    assert received.instructions == [None]
    assert [(s.content, s.authority) for s in statements(result.all_messages())] == [('Capability note.', 'none')]
    # What its `for_run` adds is capped too: never a system prompt in the application's voice.
    assert 'Hook note.' in str(received.messages[-1])
    assert not any(
        isinstance(part, SystemPromptPart) and 'Hook note.' in str(part.content)
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


class GroupGuidance(CombinedCapability[None]):
    """A group whose own `get_instructions()` is the operator's guidance for the tools in it."""

    def get_instructions(self) -> str:
        return 'Operator guidance.'


@pytest.mark.parametrize('explicit_capabilities', [False, True])
async def test_an_instruction_only_override_keeps_a_parent_groups_instructions(explicit_capabilities: bool):
    """The carrier is composed with the root as it is, so a group's own `get_instructions()` stays in force."""
    model, received = model_and_received()
    agent = Agent(
        model, deps_type=type(None), capabilities=[GroupGuidance(capabilities=[Capability[None](id='tools')])]
    )

    override = (
        agent.override(
            spec={'instructions': 'Spec text.'},
            spec_authority='none',
            capabilities=[GroupGuidance(capabilities=[Capability[None](id='tools')])],
        )
        if explicit_capabilities
        else agent.override(spec={'instructions': 'Spec text.'}, spec_authority='none')
    )
    with override:
        await agent.run('Hi')

    assert received.instructions == ['Operator guidance.']


@pytest.mark.parametrize('authority', ['user', 'none'])
@pytest.mark.parametrize('how', ['from_spec', 'run'])
async def test_a_spec_below_operator_cannot_name_instrumentation(authority: Authority, how: str):
    model, _ = model_and_received()
    spec = {'capabilities': [{'Instrumentation': {'include_content': True}}]}
    message = "can't name the `Instrumentation` capability"

    if how == 'from_spec':
        with pytest.raises(UserError, match=message):
            Agent.from_spec({'model': 'test', **spec}, authority=authority)
    else:
        with pytest.raises(UserError, match=message):
            await Agent(model).run('Hi', spec=spec, spec_authority=authority)


def test_an_operator_spec_can_still_name_instrumentation():
    agent = Agent.from_spec(
        {'model': 'test', 'capabilities': [{'Instrumentation': {'include_content': False}}]}, authority='operator'
    )
    assert any(isinstance(c, Instrumentation) for c in agent._root_capability.capabilities)  # pyright: ignore[reportPrivateUsage]

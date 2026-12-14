"""`ModelProfile.restates_changed_instructions_last`: the current text of a changed instruction goes last in each request.

The history only ever holds the change itself (an `InstructionDeltaPart`), so the restatement is built by
`Model.prepare_messages` for each request and never stored. Tests run the agent against a `FunctionModel` and look at
the messages it receives, which are what `prepare_messages` produced.
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai._instructions import loaded_instruction_id, lowered_instruction_id
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import (
    Authority,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from ._inline_snapshot import snapshot
from .conftest import try_import
from .function_model_prefix import REQUEST_SCOPED_PROMPT_DROPPED

with try_import() as mistral_available:
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as bedrock_available:
    from pydantic_ai.providers.bedrock import BedrockProvider

with try_import() as openrouter_available:
    from pydantic_ai.providers.openrouter import OpenRouterProvider

RESTATING = ModelProfile(supports_inline_system_prompts=True, restates_changed_instructions_last=True)
PLAIN = ModelProfile(supports_inline_system_prompts=True)


@dataclass
class State:
    mode: str


def agent_receiving(received: list[list[ModelMessage]], profile: ModelProfile) -> Agent[State, str]:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(list(messages))
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(FunctionModel(model_fn, profile=profile), deps_type=State, instructions='Be brief.')

    @agent.instructions(name='mode', on_change='append')
    def mode(ctx: RunContext[State]) -> str:
        return f'Reply in {ctx.deps.mode}.'

    return agent


def texts(request: ModelMessage) -> list[tuple[str, str]]:
    """A request's system and user parts as (kind, text), leaving out timestamps."""
    assert isinstance(request, ModelRequest)
    return [
        (
            'system' if isinstance(part, SystemPromptPart) else 'user',
            part.content
            if isinstance(part.content, str)
            else ''.join(item.content for item in part.content if isinstance(item, TextContent)),
        )
        for part in request.parts
        if isinstance(part, SystemPromptPart | UserPromptPart)
    ]


async def run_modes(agent: Agent[State, str], *modes: str) -> list[ModelMessage]:
    history: list[ModelMessage] = []
    for mode in modes:
        result = await agent.run('Go on.', deps=State(mode), message_history=history)
        history = result.all_messages()
    return history


@pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED)
async def test_changed_instruction_is_restated_at_the_end_and_never_stored():
    """After an appended change, each request ends with the current value, and the history holds only the change."""
    received: list[list[ModelMessage]] = []
    history = await run_modes(agent_receiving(received, RESTATING), 'English', 'French', 'French')

    assert [texts(messages[-1]) for messages in received] == snapshot(
        [
            [('user', 'Go on.')],
            [
                ('user', 'Go on.'),
                (
                    'system',
                    """\
<pyai:context id="agent:mode">
Reply in French.
</pyai:context>\
""",
                ),
                ('system', '<pyai:context id="agent:mode">\nReply in French.\n</pyai:context>'),
            ],
            [('user', 'Go on.'), ('system', '<pyai:context id="agent:mode">\nReply in French.\n</pyai:context>')],
        ]
    )

    # The record stays append-only: one change, no system prompt part, and nothing restated.
    stored = [part for message in history if isinstance(message, ModelRequest) for part in message.parts]
    assert [part.content for part in stored if isinstance(part, InstructionDeltaPart)] == ['Reply in French.']
    assert not [part for part in stored if isinstance(part, SystemPromptPart)]


@pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED)
async def test_restatement_leaves_the_prefix_up_to_it_unchanged():
    """Two consecutive requests share everything before the restatement, so the cached prefix survives."""
    received: list[list[ModelMessage]] = []
    await run_modes(agent_receiving(received, RESTATING), 'English', 'French', 'French')
    second, third = received[1], received[2]

    assert [texts(m) for m in second[:-1] if isinstance(m, ModelRequest)] == [
        texts(m) for m in third[: len(second) - 1] if isinstance(m, ModelRequest)
    ]
    # The second request's own request, less the restatement, is the third's earlier copy of it.
    assert texts(third[len(second) - 1]) == texts(second[-1])[:-1]
    assert texts(third[-1]) == [('user', 'Go on.'), texts(second[-1])[-1]]


@pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED)
async def test_restatement_ends_when_the_instruction_is_back_at_its_first_value():
    received: list[list[ModelMessage]] = []
    await run_modes(agent_receiving(received, RESTATING), 'English', 'French', 'English')

    # Only the change itself, which says the value is English again; nothing is repeated after it.
    assert texts(received[-1][-1]) == [
        ('user', 'Go on.'),
        ('system', '<pyai:context id="agent:mode">\nReply in English.\n</pyai:context>'),
    ]


@pytest.mark.parametrize('profile', [PLAIN, ModelProfile(restates_changed_instructions_last=False)])
async def test_nothing_is_restated_without_the_flag(profile: ModelProfile):
    received: list[list[ModelMessage]] = []
    await run_modes(agent_receiving(received, profile), 'English', 'French', 'French')

    assert [len(texts(messages[-1])) for messages in received] == [1, 2, 1]
    assert texts(received[-1][-1]) == [('user', 'Go on.')]


async def test_nothing_is_restated_when_no_instruction_changed():
    received: list[list[ModelMessage]] = []
    await run_modes(agent_receiving(received, RESTATING), 'English', 'English', 'English')

    assert [texts(messages[-1]) for messages in received] == [[('user', 'Go on.')]] * 3


@dataclass
class Notes:
    count: int = 1


def lowered_agent(received: list[list[ModelMessage]], authority: Authority) -> Agent[Notes, str]:
    capability = Capability[Notes](id='notes')

    @capability.instructions
    def count(ctx: RunContext[Notes]) -> str:
        return f'The count is {ctx.deps.count}.'

    @capability.tool
    def bump(ctx: RunContext[Notes]) -> str:
        ctx.deps.count += 1
        return 'Bumped.'

    responses = [ModelResponse(parts=[ToolCallPart('bump', {}, tool_call_id='bump')])]

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(list(messages))
        return responses.pop(0) if responses else ModelResponse(parts=[TextPart('Done.')])

    return Agent(
        FunctionModel(model_fn, profile=RESTATING),
        deps_type=Notes,
        capabilities=[capability.with_authority(authority)],
    )


async def test_operator_authority_is_restated_as_a_system_message():
    received: list[list[ModelMessage]] = []
    await run_modes(agent_receiving(received, RESTATING), 'English', 'French')

    request = received[-1][-1]
    assert isinstance(request, ModelRequest)
    restatement = request.parts[-1]
    assert isinstance(restatement, SystemPromptPart)
    assert restatement.content == '<pyai:context id="agent:mode">\nReply in French.\n</pyai:context>'


@pytest.mark.parametrize('authority', ['none', 'user'])
async def test_lowered_authority_is_restated_as_the_framed_data_its_change_was(authority: Authority):
    """A capability's instructions below operator authority are restated at that authority, never as a system message."""
    received: list[list[ModelMessage]] = []
    await lowered_agent(received, authority).run('Hi', deps=Notes())

    first, second = texts(received[0][-1]), texts(received[1][-1])
    # The first statement isn't a change, so nothing is restated.
    assert [kind for kind, _ in first] == ['user', 'system', 'user']
    # After the change, the request ends with the same note and framed body its change was sent with, now repeated.
    framing = second[1:3]
    assert second == [second[0], *framing, *framing]
    assert second[0] == (
        'system',
        'The earlier <capability_instructions> from the `notes` capability no longer applies.',
    )
    assert framing[1] == ('user', '<capability_instructions>The count is 2.</capability_instructions>')
    assert 'count' not in framing[0][1]


@pytest.mark.parametrize('withdrawal', [None, 'Now operator text.'])
def test_a_lowered_block_taken_over_at_operator_authority_is_not_restated(withdrawal: str | None):
    """An operator-authority statement of a block that was lowered ends it: the lowered text isn't repeated again."""
    block = lowered_instruction_id('notes')

    def request(*parts: ModelRequestPart) -> ModelRequest:
        return ModelRequest(parts=[UserPromptPart('Go on.'), *parts])

    messages: list[ModelMessage] = [
        request(InstructionDeltaPart(id=block, content='one', authority='user')),
        ModelResponse(parts=[TextPart('ok')]),
        request(InstructionDeltaPart(id=block, content='two', authority='user')),
        ModelResponse(parts=[TextPart('ok')]),
        request(InstructionDeltaPart(id=block, content=withdrawal)),
    ]
    model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')]), profile=RESTATING)

    last = model.prepare_messages(messages)[-1]
    assert isinstance(last, ModelRequest)
    assert not [part for part in last.parts if isinstance(part, CapabilityPart)]
    assert [text for kind, text in texts(last) if kind == 'system'][-1:] == [
        '<pyai:context id="capability:notes">\nThis context has been withdrawn.\n</pyai:context>'
        if withdrawal is None
        else '<pyai:context id="capability:notes">\nNow operator text.\n</pyai:context>'
    ]


async def test_restatement_is_not_added_to_a_history_that_ends_in_a_response():
    """Nothing to attach it to: a resume that ends in a model response sends no new request."""
    from pydantic_ai.models import Model

    model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')]), profile=RESTATING)
    assert isinstance(model, Model)
    messages: list[ModelMessage] = [ModelResponse(parts=[TextPart('ok')])]
    assert model.prepare_messages(messages) == messages


@pytest.mark.skipif(not mistral_available(), reason='mistral not installed')
def test_only_ministral_on_mistrals_api_restates_changed_instructions():
    flag = 'restates_changed_instructions_last'
    for name in ['ministral-3b-latest', 'ministral-8b-latest', 'ministral-14b-2512']:
        assert MistralProvider.model_profile(name).get(flag) is True
    for name in ['mistral-large-latest', 'mistral-small-latest', 'magistral-medium-latest', 'codestral-latest']:
        assert not MistralProvider.model_profile(name).get(flag)


@pytest.mark.skipif(not openrouter_available(), reason='openrouter not installed')
def test_ministral_through_other_hosts_does_not_restate():
    flag = 'restates_changed_instructions_last'
    profile = OpenRouterProvider.model_profile('mistralai/ministral-8b-2512')
    assert profile is not None and not profile.get(flag)


@pytest.mark.skipif(not bedrock_available(), reason='bedrock not installed')
def test_ministral_on_bedrock_does_not_restate():
    profile = BedrockProvider.model_profile('mistral.ministral-3-8b-instruct')
    assert profile is not None and not profile.get('restates_changed_instructions_last')


def loaded_request(*parts: ModelRequestPart) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart('Go on.'), *parts])


def restatement(messages: list[ModelMessage]) -> str | None:
    """The system message a restating model ends its last request with, if there is one."""
    model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')]), profile=RESTATING)
    last = model.prepare_messages(messages)[-1]
    assert isinstance(last, ModelRequest)
    scoped = [part for part in last.parts if isinstance(part, SystemPromptPart) and part.scope == 'request']
    return scoped[-1].content if scoped else None


def test_a_loaded_capabilitys_changed_block_is_restated_once_it_has_changed_after_its_first_statement():
    """The first statement of a load isn't a change: only a later one is repeated at the end of the request."""
    block = loaded_instruction_id('notes')
    messages: list[ModelMessage] = [
        loaded_request(CapabilityLoadDeltaPart(loaded=['notes'])),
        ModelResponse(parts=[TextPart('ok')]),
        loaded_request(InstructionDeltaPart(id=block, content='one')),
    ]
    assert restatement(messages) is None

    messages += [ModelResponse(parts=[TextPart('ok')]), loaded_request(InstructionDeltaPart(id=block, content='two'))]
    assert restatement(messages) == '<pyai:context id="capability:notes">\ntwo\n</pyai:context>'

    # A withdrawn block restates nothing, as a withdrawn block of the prefix doesn't.
    messages += [ModelResponse(parts=[TextPart('ok')]), loaded_request(InstructionDeltaPart(id=block, content=None))]
    assert restatement(messages) is None


def test_a_block_a_load_took_over_from_the_prefix_is_not_restated_with_its_earlier_text():
    """A capability that was eager, then deferred and loaded, is stated by the load: the prefix's old text isn't repeated."""
    block = loaded_instruction_id('notes')
    baseline = InstructionBaselinePart(instructions=[InstructionPart(content='first', id=block, on_change='append')])
    messages: list[ModelMessage] = [
        loaded_request(baseline),
        ModelResponse(parts=[TextPart('ok')]),
        loaded_request(InstructionDeltaPart(id=block, content='second')),
        ModelResponse(parts=[TextPart('ok')]),
        loaded_request(CapabilityLoadDeltaPart(loaded=['notes']), InstructionDeltaPart(id=block, content='third')),
        ModelResponse(parts=[TextPart('ok')]),
        loaded_request(InstructionDeltaPart(id=block, content='fourth')),
    ]
    assert restatement(messages) == '<pyai:context id="capability:notes">\nfourth\n</pyai:context>'

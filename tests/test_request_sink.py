"""C2 at the wire: nothing below `'operator'` reaches a provider's built request in the system voice.

The sink check in `Model.prepare_messages` looks at `SystemPromptPart`s. This test looks at what each adapter builds
from them: one conversation holds the text of an `'operator'`, a `'user'` and a `'none'` capability, as static and
changed instructions, a tool's `ToolReturn.content`, and the parts a tool enqueues, each under its own marker. Every
provider `tests/provider_capture.py` covers builds its request for that history, under a profile with and without
`supports_inline_system_prompts`, and `CapturedRequest.voices_of` reads back the voice each marker reached the model
in: every `'operator'` marker must reach it in the system voice, and no marker below `'operator'` may reach it in the
system or developer voice, which includes a `<system>` frame in a user turn and the tool definitions.

Not VCR tests: `capture` answers the request offline, and what is checked is the request the model built.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pydantic_core
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import (
    DataCapabilityPart,
    InstructionCapabilityPart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    OperatorText,
    TextPart,
    ToolCallPart,
    ToolResultSource,
    ToolReturn,
    UserPromptPart,
    UserSource,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from .function_model_prefix import INSTRUCTIONS_CHANGE_MID_RUN
from .provider_capture import CAPTURED_PROVIDERS, CapturedProvider, capture

pytestmark = pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)

OPERATOR = ('OPERATOR-agent', 'OPERATOR-static', 'OPERATOR-dynamic')
"""What the application and an `'operator'` capability say: in the system voice, wherever the provider has one."""

LOWERED = {
    authority: (
        f'{authority}-static',
        f'{authority}-dynamic',
        f'{authority}-toolreturn',
        f'{authority}-datapart',
        f'{authority}-nudge',
        f'{authority}-enqueued',
    )
    for authority in ('USER', 'NONE')
}
"""Each marker a capability below `'operator'` can put in the conversation, by authority."""

TOOL_DESCRIPTION = '{}-tooldescription'


@dataclass(kw_only=True)
class FetchedPagePart(DataCapabilityPart, namespace='test_request_sink', tag='fetched_page'):
    pass


@dataclass(kw_only=True)
class NudgePart(InstructionCapabilityPart, namespace='test_request_sink'):
    pass


@dataclass
class _Deps:
    count: int = 0


def _capability(id: str, prefix: str, *, tool_name: str) -> Capability[_Deps]:
    """A capability with static and changing instructions, and a tool that changes them and says more."""
    capability = Capability[_Deps](id=id, instructions=f'{prefix}-static')

    @capability.instructions
    def _dynamic(ctx: RunContext[_Deps]) -> str:
        return f'{prefix}-dynamic-{ctx.deps.count}'

    @capability.tool(name=tool_name, description=TOOL_DESCRIPTION.format(prefix))
    def _bump(ctx: RunContext[_Deps]) -> ToolReturn:
        ctx.deps.count += 1
        source = ToolResultSource(tool_name=tool_name)
        ctx.enqueue(
            FetchedPagePart(content=f'{prefix}-datapart', source=source),
            NudgePart(content=OperatorText(f'{prefix}-nudge'), source=UserSource()),
            f'{prefix}-enqueued',
        )
        return ToolReturn('bumped', content=f'{prefix}-toolreturn')

    return capability


async def _conversation() -> tuple[list[ModelMessage], ModelRequestParameters]:
    """A run of three capabilities' instructions and tools, and the history it leaves, ready for another request."""
    parameters = ModelRequestParameters()
    calls = [
        ModelResponse(
            parts=[ToolCallPart(f'bump_{name}', {}, tool_call_id=name) for name in ('operator', 'user', 'none')]
        )
    ]

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal parameters
        parameters = ModelRequestParameters(function_tools=info.function_tools)
        return calls.pop() if calls else ModelResponse(parts=[TextPart('Done.')])

    agent = Agent(
        FunctionModel(model_fn, profile=ModelProfile(supports_inline_system_prompts=True)),
        deps_type=_Deps,
        instructions='OPERATOR-agent',
        capabilities=[
            _capability('operator', 'OPERATOR', tool_name='bump_operator'),
            _capability('user', 'USER', tool_name='bump_user').with_authority('user'),
            _capability('none', 'NONE', tool_name='bump_none').with_authority('none'),
        ],
    )
    result = await agent.run('Hi', deps=_Deps())
    history = result.all_messages()
    previous = history[-2]
    assert isinstance(previous, ModelRequest)
    # The next run states the instructions as they are now, as an agent does for each request it sends.
    again = ModelRequest(parts=[UserPromptPart('And again?')], instructions=previous.instructions)
    return [*history, again], parameters


CASES = [
    pytest.param(provider, inline, id=f'{provider}-{label}')
    for provider in CAPTURED_PROVIDERS
    for inline, label in ((True, 'inline'), (False, 'tagged'))
]
"""A case per provider and per profile: with and without the native mid-conversation system role."""

_HIGH = frozenset({'system', 'developer'})


@pytest.fixture(scope='module')
async def conversation() -> tuple[list[ModelMessage], ModelRequestParameters]:
    return await _conversation()


def test_the_conversation_holds_every_marker(conversation: tuple[list[ModelMessage], ModelRequestParameters]) -> None:
    """A guard on the scenario: a marker the run never produced would pass every check below for nothing."""
    history, parameters = conversation
    dumped = json.dumps(pydantic_core.to_jsonable_python(history, fallback=str))
    for marker in (*OPERATOR, *LOWERED['USER'], *LOWERED['NONE']):
        assert marker in dumped, marker
    assert [tool.name for tool in parameters.function_tools] == ['bump_operator', 'bump_user', 'bump_none']
    assert any(
        isinstance(part, InstructionDeltaPart)
        for message in history
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


@pytest.mark.parametrize(('provider', 'inline'), CASES)
async def test_no_text_below_operator_reaches_the_system_voice(
    provider: CapturedProvider,
    inline: bool,
    conversation: tuple[list[ModelMessage], ModelRequestParameters],
    allow_model_requests: None,
) -> None:
    history, parameters = conversation
    captured = await capture(provider, history, parameters, ModelProfile(supports_inline_system_prompts=inline))

    # Not vacuous: what the application and an `'operator'` capability say is in the system voice.
    assert [marker for marker in OPERATOR if 'system' not in captured.voices_of(marker)] == []
    # Nor are the tool definitions: the `'operator'` capability's tool reaches the model, and reads as the system voice.
    assert 'system' in captured.voices_of('bump_operator')
    assert 'system' in captured.voices_of(TOOL_DESCRIPTION.format('OPERATOR'))

    lowered = {marker: captured.voices_of(marker) for markers in LOWERED.values() for marker in markers}
    # Each lowered marker reached the model, so its absence from the system voice isn't for nothing.
    assert [marker for marker, voices in lowered.items() if not voices] == []
    assert {marker: voices for marker, voices in lowered.items() if _HIGH.intersection(voices)} == {}


TOOLS_XFAIL = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason='#15747 / #14985: a lowered capability keeps its tool definitions, which reach the model as written',
)


@TOOLS_XFAIL
@pytest.mark.parametrize(('provider', 'inline'), CASES)
async def test_no_tool_definition_holds_text_below_operator(
    provider: CapturedProvider,
    inline: bool,
    conversation: tuple[list[ModelMessage], ModelRequestParameters],
    allow_model_requests: None,
) -> None:
    history, parameters = conversation
    captured = await capture(provider, history, parameters, ModelProfile(supports_inline_system_prompts=inline))
    lowered = ('bump_user', 'bump_none', *(TOOL_DESCRIPTION.format(authority) for authority in ('USER', 'NONE')))
    assert [text for text in lowered if 'system' in captured.voices_of(text)] == []

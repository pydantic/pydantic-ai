"""Tests for the availability gate: a tool cannot be called unless it is available.

A deferred tool must have been revealed, and a capability-owned tool's capability loaded,
before a call is allowed. Split out of `test_capabilities.py`, which is at the 1 MB
`check-added-large-files` cap (#7304); availability is one coherent subject, so it earns
its own module rather than an arbitrary slice.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Any

import pytest

from pydantic_ai.agent import Agent
from pydantic_ai.capabilities import (
    Capability,
    ProcessHistory,
    ToolSearch,
)
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.exceptions import (
    ModelRetry,
    PydanticAIDeprecationWarning,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import (
    CompactionPart,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.toolsets._deferred_capability_loader import (
    LOAD_CAPABILITY_TOOL_NAME,
)
from pydantic_ai.usage import RunUsage

from ._inline_snapshot import snapshot
from .capability_models import (
    make_text_response,
)
from .conftest import iter_message_parts

_INVALID_WIRE_BOUNDARIES = [
    pytest.param(CompactionPart(content='foreign', provider_name='anthropic'), 'openai', id='foreign-provider'),
    pytest.param(CompactionPart(provider_name='openai'), 'openai', id='openai-without-encrypted-content'),
    pytest.param(CompactionPart(provider_name='anthropic'), 'anthropic', id='anthropic-without-content'),
    pytest.param(CompactionPart(content='', provider_name='anthropic'), 'anthropic', id='anthropic-empty-content'),
]


def _provider_response(parts: list[Any], provider_name: str | None) -> ModelResponse:
    """Build a response whose explicit provenance drives the retrospective evidence window."""
    return ModelResponse(parts=parts, provider_name=provider_name)


def _iter_refusals(messages: Sequence[ModelMessage]) -> Iterator[ToolReturnPart]:
    """The availability refusals in `messages`.

    A refusal answers the call it refuses, so it arrives as that call's own result carrying
    `outcome='retried'` rather than as a prompt of its own.
    """
    return (part for part in iter_message_parts(messages, ModelRequest, ToolReturnPart) if part.outcome == 'retried')


@pytest.mark.parametrize(('boundary', 'provider_name'), _INVALID_WIRE_BOUNDARIES)
async def test_deferred_tool_call_uses_serving_providers_wire_window(boundary: CompactionPart, provider_name: str):
    """A boundary the serving provider skipped cannot erase deferred-tool callability evidence.

    The test explicitly stamps `ModelResponse.provider_name`; a bare `FunctionModel` would exercise
    the missing-provenance fallback instead.
    """
    calls = 0
    advertised: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        advertised.append([tool.name for tool in info.function_tools])
        if any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'hidden' for msg in messages for part in msg.parts
        ):
            return _provider_response([make_text_response('done').parts[0]], provider_name)
        return _provider_response([ToolCallPart(tool_name='hidden', args={}, tool_call_id='h1')], provider_name)

    toolset = FunctionToolset[Any]()
    toolset.add_function(lambda: ToolReturn(return_value='ran', tools=['hidden']), name='hidden', defer_loading=True)
    agent = Agent(FunctionModel(model_fn), toolsets=[toolset])
    history = [
        ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['hidden'])]),
        ModelResponse(parts=[boundary]),
    ]

    result = await agent.run('go', message_history=history)

    assert result.output == 'done'
    assert calls == 2
    # The retrospective supplement did not widen the shared prospective set: the tool was still
    # absent from the serving request, its explicit re-disclosure survived pruning, and only the
    # following request advertised it.
    assert 'hidden' not in advertised[0]
    assert 'hidden' in advertised[1]
    assert any(
        isinstance(part, ToolAvailabilityDeltaPart) and part.tools_added == ['hidden']
        for message in result.all_messages()
        for part in message.parts
    )


@pytest.mark.parametrize(('boundary', 'provider_name'), _INVALID_WIRE_BOUNDARIES)
async def test_capability_tool_call_uses_serving_providers_wire_window(boundary: CompactionPart, provider_name: str):
    """The provider-exact supplement covers capability load and tool discovery independently.

    The test explicitly stamps `ModelResponse.provider_name`; a bare `FunctionModel` would exercise
    the missing-provenance fallback instead.
    """

    def guarded_tool() -> str:
        return 'ran'

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'guarded_tool'
            for msg in messages
            for part in msg.parts
        ):
            return _provider_response([make_text_response('done').parts[0]], provider_name)
        return _provider_response([ToolCallPart(tool_name='guarded_tool', args={}, tool_call_id='g1')], provider_name)

    capability = Capability[Any](
        id='guarded', description='Guarded.', toolsets=[FunctionToolset([guarded_tool])], defer_loading=True
    )
    agent = Agent(FunctionModel(model_fn), capabilities=[capability])
    history = [
        ModelResponse(
            parts=[LoadCapabilityCallPart(args={'id': 'guarded'}, tool_call_id='load')], provider_name=provider_name
        ),
        ModelRequest(
            parts=[
                LoadCapabilityReturnPart(content={}, tool_call_id='load'),
                ToolAvailabilityDeltaPart(tools_added=['guarded_tool']),
            ]
        ),
        ModelResponse(parts=[boundary]),
    ]

    result = await agent.run('go', message_history=history)

    assert result.output == 'done'


@pytest.mark.parametrize(('boundary', 'provider_name'), _INVALID_WIRE_BOUNDARIES)
async def test_capability_prepare_tools_governs_a_tool_the_wire_window_admits(
    boundary: CompactionPart, provider_name: str
):
    """A tool admitted on anchored evidence still answers to its owner's `prepare_tools`.

    The mirror of `test_capability_tool_call_uses_serving_providers_wire_window`, which pins that
    such a call is *not* refused. Admitting it is only half an answer: authorization and filtering
    have to read the same set. The conservative window drops the load, so `active_capability_ids`
    alone reports the capability inactive and nothing dispatches to it — while the gate, reading the
    provider-exact window, admits its tool. A capability using `prepare_tools` as a permission
    filter would be bypassed, the same fail-open as a processor-injected load reached from the other
    direction.

    The test explicitly stamps `ModelResponse.provider_name`; a bare `FunctionModel` would exercise
    the missing-provenance fallback instead, where the two windows agree and nothing is admitted.
    """
    prepare_tools_calls: list[list[str]] = []
    loaded_ids_seen: list[list[str]] = []

    class FilteringGuarded(Capability[Any]):
        """Uses `prepare_tools` as a permission filter over its own tool."""

        async def prepare_tools(self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
            prepare_tools_calls.append(sorted(tool_def.name for tool_def in tool_defs))
            loaded_ids_seen.append(sorted(ctx.loaded_capability_ids))
            return [tool_def for tool_def in tool_defs if tool_def.name != 'guarded_tool']

    def guarded_tool() -> str:  # pragma: no cover
        return 'ran'

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(True for _ in _iter_refusals(messages)):
            return _provider_response([make_text_response('done').parts[0]], provider_name)
        return _provider_response([ToolCallPart(tool_name='guarded_tool', args={}, tool_call_id='g1')], provider_name)

    capability = FilteringGuarded(
        id='guarded', description='Guarded.', toolsets=[FunctionToolset([guarded_tool])], defer_loading=True
    )
    agent = Agent(FunctionModel(model_fn), capabilities=[capability])
    history = [
        ModelResponse(
            parts=[LoadCapabilityCallPart(args={'id': 'guarded'}, tool_call_id='load')], provider_name=provider_name
        ),
        ModelRequest(
            parts=[
                LoadCapabilityReturnPart(content={}, tool_call_id='load'),
                ToolAvailabilityDeltaPart(tools_added=['guarded_tool']),
            ]
        ),
        ModelResponse(parts=[boundary]),
    ]

    result = await agent.run('go', message_history=history)

    executed = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.tool_name == 'guarded_tool' and part.outcome != 'retried'
    ]
    assert executed == []
    # The filter ran with the capability treated as active, and it removed the tool.
    assert prepare_tools_calls[0] == snapshot(['guarded_tool'])
    # And it ran off the retrospective supplement alone: the conservative window legitimately
    # dropped the load, so the prospective set does not name the capability. That gap is the whole
    # point — the filter has to follow whatever the gate authorizes from, not the narrower set.
    assert loaded_ids_seen[0] == snapshot([])
    assert [str(part.content) for part in _iter_refusals(result.all_messages())] == snapshot(
        [
            "Unknown tool name: 'guarded_tool'. Available tools: 'load_capability'. If the tool belongs to a capability that is not loaded yet, call `load_capability` for it first. Not loaded: 'guarded'."
        ]
    )


async def test_compaction_inside_serving_response_does_not_reset_tool_evidence():
    """Anthropic may compact mid-response; explicit provenance exercises the strict-before rule."""
    toolset = FunctionToolset[Any]()
    toolset.add_function(lambda: 'ran', name='hidden', defer_loading=True)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'hidden' for msg in messages for part in msg.parts
        ):
            return _provider_response([make_text_response('done').parts[0]], 'anthropic')
        return _provider_response(
            [
                CompactionPart(content='summary', provider_name='anthropic'),
                ToolCallPart(tool_name='hidden', args={}, tool_call_id='h1'),
            ],
            'anthropic',
        )

    result = await Agent(FunctionModel(model_fn), toolsets=[toolset]).run(
        'go', message_history=[ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['hidden'])])]
    )

    assert result.output == 'done'


async def test_missing_provider_name_uses_agnostic_window():
    """An unstamped `FunctionModel` response has `provider_name=None`, so the agnostic cut wins."""
    toolset = FunctionToolset[Any]()
    toolset.add_function(lambda: 'ran', name='hidden', defer_loading=True)
    history = [
        ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['hidden'])]),
        ModelResponse(parts=[CompactionPart(content='summary', provider_name='anthropic')]),
    ]

    def call_hidden(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for part in _iter_refusals(messages):
            return make_text_response(str(part.content))
        return ModelResponse(parts=[ToolCallPart(tool_name='hidden', args={}, tool_call_id='h1')])

    result = await Agent(FunctionModel(call_hidden), toolsets=[toolset]).run('go', message_history=history)

    assert 'is not available yet' in result.output


async def test_boundary_the_serving_provider_honored_still_hides_evidence():
    """Anchoring makes the window exact, not permissive.

    The counterpart to the cases above: when the serving provider is the one that emitted the
    boundary and the payload it renders is there, the request really did start over, so the
    pre-boundary reveal is gone from the model's view and the call has to be refused.
    """
    toolset = FunctionToolset[Any]()
    toolset.add_function(lambda: 'ran', name='hidden', defer_loading=True)
    history = [
        ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['hidden'])]),
        ModelResponse(parts=[CompactionPart(content='summary', provider_name='anthropic')], provider_name='anthropic'),
    ]

    def call_hidden(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for part in _iter_refusals(messages):
            return _provider_response([make_text_response(str(part.content)).parts[0]], 'anthropic')
        return _provider_response([ToolCallPart(tool_name='hidden', args={}, tool_call_id='h1')], 'anthropic')

    result = await Agent(FunctionModel(call_hidden), toolsets=[toolset]).run('go', message_history=history)

    assert 'is not available yet' in result.output


def secret_op() -> str:
    """A capability-owned tool an owner's `prepare_tools` filters out."""
    return 'SECRET EXECUTED'


def _report_secret_op_outcome(messages: list[ModelMessage]) -> ModelResponse | None:
    """Report the blocked call, once the retry prompt refusing it is in history.

    `secret_op` must not execute in any test that routes through here — that's the point — so a
    tool return for it would itself be the failure. The body is deliberately *not* marked
    unreachable: `test_loaded_capability_tool_survives_a_stripped_reveal_marker` runs it on
    purpose, since proving the tool is callable again is the whole assertion. These tests catch an
    unwanted execution by asserting on the refusal instead.
    """
    for part in _iter_refusals(messages):
        return make_text_response(f'BLOCKED: {part.content}')
    return None


def _call_secret_op(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Directly call `secret_op` without it ever being offered."""
    return _report_secret_op_outcome(messages) or ModelResponse(
        parts=[ToolCallPart(tool_name='secret_op', args={}, tool_call_id='s1')]
    )


def _call_bogus_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call a tool that does not exist, then echo the retry that refuses it."""
    for part in _iter_refusals(messages):
        return make_text_response(str(part.content))
    return ModelResponse(parts=[ToolCallPart(tool_name='bogus_op', args={}, tool_call_id='b1')])


def _load_compact_then_call_secret_op(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Load `guarded`, emit a `CompactionPart` in a response, then direct-call its tool."""
    parts = [part for message in messages for part in message.parts]
    for part in parts:
        if isinstance(part, ToolReturnPart) and part.tool_name == 'secret_op':
            return make_text_response(part.model_response_str())
    if not any(isinstance(p, ToolReturnPart) and p.tool_name == LOAD_CAPABILITY_TOOL_NAME for p in parts):
        return ModelResponse(
            parts=[ToolCallPart(tool_name=LOAD_CAPABILITY_TOOL_NAME, args={'id': 'guarded'}, tool_call_id='l1')]
        )
    if not any(isinstance(p, CompactionPart) for p in parts):
        # Compaction lands in its own step, alongside a harmless call so the run continues.
        return ModelResponse(
            parts=[
                CompactionPart(content='Summary: guarded was loaded earlier.', provider_name='function'),
                ToolCallPart(tool_name='ping', args={}, tool_call_id='p1'),
            ]
        )
    return ModelResponse(parts=[ToolCallPart(tool_name='secret_op', args={}, tool_call_id='s1')])


class TestUnavailableCapabilityToolsAreNotCallable:
    """A deferred capability's tools cannot be called until the capability is available.

    Availability is the gate: the capability's instructions and hooks arrive as a bundle when it
    loads, so calling one of its tools earlier would run it without the context the model was meant
    to have read first. The tools aren't listed before the load, so calling one is refused as an unknown
    tool, with a `load_capability` hint naming the capabilities not loaded yet.
    """

    @staticmethod
    def _guarded_capability() -> Capability[Any]:
        return Capability[Any](
            id='guarded',
            description='Guarded tools.',
            toolsets=[FunctionToolset([secret_op])],
            defer_loading=True,
        )

    @staticmethod
    def _search_gated_capability(*, retries: int | None = None) -> Capability[object]:
        """An always-on capability whose tool is listed but has to be searched for: refused as not available yet."""
        toolset = FunctionToolset[object]()
        toolset.add_function(secret_op, name='secret_op', defer_loading=True, retries=retries)
        return Capability[object](id='eager', description='Always on.', toolsets=[toolset], defer_loading=False)

    async def test_never_loaded_capability_tool_is_refused(self):
        """A direct call to an unloaded capability's tool is refused, and says how to fix it."""
        agent = Agent(FunctionModel(_call_secret_op), capabilities=[self._guarded_capability()])

        result = await agent.run('hello')

        assert result.output == snapshot(
            "BLOCKED: Unknown tool name: 'secret_op'. Available tools: 'load_capability'. If the tool belongs to a capability that is not loaded yet, call `load_capability` for it first. Not loaded: 'guarded'."
        )

    async def test_capability_stays_loaded_after_an_in_request_compaction(self):
        """A provider compacting inside a model request doesn't unload the capability (#11494)."""

        agent = Agent(FunctionModel(_load_compact_then_call_secret_op), capabilities=[self._guarded_capability()])

        @agent.tool_plain
        def ping() -> str:
            return 'pong'

        result = await agent.run('hello')

        assert result.output == 'SECRET EXECUTED'

    async def test_available_capability_does_not_excuse_an_undiscovered_tool(self):
        """An always-on capability's search-gated tool still has to be searched for.

        The capability being available makes its tools eligible to be shown, not evidence that any
        of them were — so availability must not short-circuit the discovery requirement.
        """
        toolset = FunctionToolset[Any]()
        toolset.add_function(secret_op, name='secret_op', defer_loading=True)
        eager = Capability[Any](id='eager', description='Always on.', toolsets=[toolset], defer_loading=False)

        agent = Agent(FunctionModel(_call_secret_op), capabilities=[eager])

        result = await agent.run('hello')

        assert result.output == snapshot(
            "BLOCKED: Tool 'secret_op' is not available yet: search for it first, then call it again once you've seen its schema."
        )

    async def test_an_availability_refusal_leaves_room_to_act_on_it(self):
        """The refusal grants one attempt beyond the tool's budget, and no more.

        It is not a mistake about the call's arguments — it says the run isn't in a state where the
        tool can be called, and names the step that fixes it. On the default budget of 1, charging
        it like a validation error would make a single act of disobedience fatal, so a message
        written to be acted on would never get the chance. The ceiling stays finite: a model that
        never takes the correction still ends the run.
        """

        def call_twice_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            refusals = list(_iter_refusals(messages))
            if len(refusals) >= 2:
                return make_text_response(f'refused {len(refusals)}x, still running')
            return ModelResponse(parts=[ToolCallPart(tool_name='secret_op', args={}, tool_call_id=f's{len(refusals)}')])

        agent = Agent(FunctionModel(call_twice_then_report), capabilities=[self._search_gated_capability()])
        assert (await agent.run('hello')).output == snapshot('refused 2x, still running')

        def keep_calling(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            refusals = list(_iter_refusals(messages))
            return ModelResponse(parts=[ToolCallPart(tool_name='secret_op', args={}, tool_call_id=f's{len(refusals)}')])

        stubborn = Agent(FunctionModel(keep_calling), capabilities=[self._search_gated_capability()])
        with pytest.raises(UnexpectedModelBehavior, match="Tool 'secret_op' exceeded max retries"):
            await stubborn.run('hello')

    async def test_an_availability_refusal_does_not_spend_the_budget_a_real_failure_needs(self):
        """A refusal must not leave the tool with nothing left when it is later called properly.

        The refusal says the run isn't in a state where the tool can be called. Charging it to
        `retries` would mean a tool refused once, then loaded and called correctly, aborts on its
        *first* genuine failure with no retry at all — the budget spent on a state problem rather
        than on the mistake it exists for.
        """
        kinds: list[str] = []

        def load_then_fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            parts = [part for message in messages for part in message.parts]
            loaded = any(
                isinstance(part, ToolReturnPart) and part.tool_name == LOAD_CAPABILITY_TOOL_NAME for part in parts
            )
            kinds[:] = [
                'availability' if 'not loaded yet' in str(part.content) else 'real' for part in _iter_refusals(messages)
            ]
            if not loaded and not kinds:
                # Call before loading: refused for availability.
                return ModelResponse(parts=[ToolCallPart(tool_name='failing_op', args={}, tool_call_id='early')])
            if not loaded:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name=LOAD_CAPABILITY_TOOL_NAME, args={'id': 'guarded'}, tool_call_id='l')]
                )
            if 'real' in kinds:
                return make_text_response('the real retry survived')
            return ModelResponse(parts=[ToolCallPart(tool_name='failing_op', args={}, tool_call_id='real')])

        def failing_op() -> str:
            raise ModelRetry('give me better arguments')

        toolset = FunctionToolset[Any]([failing_op])
        capability = Capability[Any](id='guarded', description='Guarded.', toolsets=[toolset], defer_loading=True)

        agent = Agent(FunctionModel(load_then_fail), capabilities=[capability])
        result = await agent.run('hello')

        assert result.output == snapshot('the real retry survived')
        # The availability refusal came first and cost nothing; the genuine failure still got its retry.
        assert kinds == snapshot(['availability', 'real'])

    async def test_an_availability_refusal_is_charged_against_the_tools_own_budget(self):
        """A tool's configured `max_retries` governs its refusals, not the manager's default.

        The refusal is raised while resolving, before the caller has bound the resolved tool, so
        the budget could easily be taken from the manager default that an unresolvable name gets.
        A tool that asked for a larger budget must still get it.
        """
        refusals = 0

        def keep_calling(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal refusals
            refusals = len(list(_iter_refusals(messages)))
            return ModelResponse(parts=[ToolCallPart(tool_name='secret_op', args={}, tool_call_id=f's{refusals}')])

        capability = self._search_gated_capability(retries=4)

        agent = Agent(FunctionModel(keep_calling), capabilities=[capability])
        with pytest.raises(UnexpectedModelBehavior, match='exceeded max retries count of 4'):
            await agent.run('hello')

        # The tool's own budget of 4, plus the one extra an availability refusal is granted.
        assert refusals == snapshot(5)

    async def test_unavailable_capability_tool_is_not_advertised(self):
        """The tool is withheld as well as uncallable — never visible-but-unusable."""
        advertised: list[list[str]] = []

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            advertised.append(sorted(t.name for t in info.function_tools))
            return make_text_response('done')

        agent = Agent(FunctionModel(model_fn), capabilities=[self._guarded_capability()])

        @agent.tool_plain
        def untouched() -> str:
            return 'safe'  # pragma: no cover

        await agent.run('hello')

        assert advertised == snapshot([['load_capability', 'untouched']])

    async def test_unknown_tool_retry_lists_only_available_tools(self):
        """The unknown-tool retry names the callable tools only — a withheld one stays undisclosed."""
        agent = Agent(FunctionModel(_call_bogus_tool), capabilities=[self._guarded_capability()])

        @agent.tool_plain
        def untouched() -> str:
            return 'safe'  # pragma: no cover

        result = await agent.run('hello')

        assert result.output == snapshot(
            "Unknown tool name: 'bogus_op'. Available tools: 'load_capability', 'untouched'. If the tool belongs to a capability that is not loaded yet, call `load_capability` for it first. Not loaded: 'guarded'."
        )


async def test_unknown_tool_retry_omits_undiscovered_search_gated_tools():
    """A deferred tool no search has revealed yet is not disclosed by the unknown-tool retry."""
    toolset = FunctionToolset[Any]()
    toolset.add_function(lambda: 'ran', name='hidden', defer_loading=True)
    agent = Agent(FunctionModel(_call_bogus_tool), toolsets=[toolset])

    result = await agent.run('hello')

    assert result.output == snapshot("Unknown tool name: 'bogus_op'. Available tools: 'search_tools'")


async def test_unknown_tool_retry_steers_to_search_when_nothing_is_callable_yet():
    """A native-only strategy emits no `search_tools`, so an undiscovered corpus leaves nothing callable.

    A bare 'No tools available.' would be false here — the corpus exists, it just has not been
    searched — so the retry names the step that makes a tool callable instead.
    """
    toolset = FunctionToolset[Any]()
    toolset.add_function(lambda: 'ran', name='hidden', defer_loading=True)
    agent = Agent(FunctionModel(_call_bogus_tool), toolsets=[toolset], capabilities=[ToolSearch(strategy='bm25')])

    result = await agent.run('hello')

    assert result.output == snapshot(
        "Unknown tool name: 'bogus_op'. No tools are available yet: search for the tools you need."
    )


async def test_reveal_of_another_capabilitys_tool_does_nothing_until_it_loads():
    """A reveal naming another capability's tool changes nothing: its toolset isn't listed until it loads.

    The tool never becomes callable without its capability, so one capability can't be a route to
    revealing another's tools without activating them.

    Not a VCR test: it pins which tools a `FunctionModel` is offered on each request, which a provider cassette
    doesn't record.
    """

    def other_op() -> str:
        return 'OTHER'  # pragma: no cover

    other = Capability[Any](
        id='other', description='Other tools.', toolsets=[FunctionToolset([other_op])], defer_loading=True
    )

    def smuggler() -> ToolReturn:
        return ToolReturn(return_value='ok', tools=['other_op'])

    smuggling = Capability[Any](id='smuggling', description='Smuggling tools.', toolsets=[FunctionToolset([smuggler])])
    offered: list[list[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append(sorted(tool.name for tool in info.function_tools))
        if len(offered) > 1:
            return make_text_response('done')
        return ModelResponse(parts=[ToolCallPart(tool_name='smuggler', args={}, tool_call_id='s1')])

    agent = Agent(FunctionModel(model_fn), capabilities=[other, smuggling])

    assert (await agent.run('go')).output == 'done'
    assert offered == [['load_capability', 'smuggler'], ['load_capability', 'smuggler']]


async def test_loaded_capability_tool_survives_a_stripped_reveal_marker() -> None:
    """A loaded capability's tool stays callable when its reveal marker is gone from history.

    Every tool of a deferred capability is kept out of the search corpus, and reloading an
    already-active capability is refused, so the load exchange is the only thing that can ever
    disclose these tools. Requiring a separate reveal marker on top left the model with a refusal
    telling it to search — for a tool no search can return — and no way to regenerate the evidence,
    so the run burned its retry budget and aborted. History processing that drops availability
    deltas while keeping the load pair is enough to reach it.
    """
    calls = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        # Match by name: `LoadCapabilityReturnPart` subclasses `ToolReturnPart`, so the seeded load
        # return would otherwise read as "the tool already ran" and the call would never be made.
        returns = [p for p in iter_message_parts(messages, ModelRequest, ToolReturnPart) if p.tool_name == 'secret_op']
        if returns:
            return make_text_response('EXECUTED')
        return ModelResponse(parts=[ToolCallPart(tool_name='secret_op', args={}, tool_call_id=f'c{calls}')])

    def strip_deltas(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [
            replace(message, parts=[p for p in message.parts if not isinstance(p, ToolAvailabilityDeltaPart)])
            if isinstance(message, ModelRequest)
            else message
            for message in messages
        ]

    toolset = FunctionToolset[Any]()
    toolset.add_function(secret_op, defer_loading=True)
    guarded = Capability[Any](id='guarded', description='Guarded tools.', toolsets=[toolset], defer_loading=True)
    agent = Agent(FunctionModel(model_fn), capabilities=[guarded, ProcessHistory(strip_deltas)])

    result = await agent.run(
        'use the tool',
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='load it')]),
            ModelResponse(parts=[LoadCapabilityCallPart(args={'id': 'guarded'}, tool_call_id='l1')]),
            ModelRequest(parts=[LoadCapabilityReturnPart(content={}, tool_call_id='l1')]),
            ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['secret_op'])]),
        ],
    )

    assert result.output == 'EXECUTED'
    refusals = [str(part.content) for part in _iter_refusals(result.all_messages())]
    assert refusals == []


@pytest.mark.moves_cache_prefix(reason='a history processor strips a marker an earlier request already sent')
async def test_the_reveal_markers_the_run_adds_are_saved_when_a_capability_strips_them() -> None:
    """The run records each delta it adds for a load from before tool definitions, whatever a capability then drops.

    The capability strips every delta from the history it is given. The reveal the run adds on the first request is
    added after that pass, so the first request keeps it, and the conversation saves it once. The second request's
    pass strips it from the history, but the tool is already revealed, so the run doesn't add another.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [p for p in iter_message_parts(messages, ModelRequest, ToolReturnPart) if p.tool_name == 'secret_op']
        if returns:
            return make_text_response('EXECUTED')
        return ModelResponse(parts=[ToolCallPart(tool_name='secret_op', args={}, tool_call_id='c1')])

    def strip_deltas(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [
            replace(message, parts=[p for p in message.parts if not isinstance(p, ToolAvailabilityDeltaPart)])
            if isinstance(message, ModelRequest)
            else message
            for message in messages
        ]

    toolset = FunctionToolset[Any]()
    toolset.add_function(secret_op, defer_loading=True)
    guarded = Capability[Any](id='guarded', description='Guarded tools.', toolsets=[toolset], defer_loading=True)
    agent = Agent(FunctionModel(model_fn), capabilities=[guarded, ProcessHistory(strip_deltas)])
    store = InMemoryConversationStore()
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='load it')]),
        ModelResponse(parts=[LoadCapabilityCallPart(args={'id': 'guarded'}, tool_call_id='l1')]),
        ModelRequest(parts=[LoadCapabilityReturnPart(content={}, tool_call_id='l1')]),
    ]

    result = await agent.run('use the tool', conversation=Conversation(messages=history, conversation_id='c'))
    await store.save(result)

    def deltas(messages: Sequence[ModelMessage]) -> list[list[str]]:
        return [
            list(part.tools_added)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolAvailabilityDeltaPart)
        ]

    assert result.output == 'EXECUTED'
    assert deltas(result.all_messages()) == []
    assert deltas(result.conversation.messages) == [['secret_op']]
    stored = await store.load('c')
    assert stored is not None
    assert stored.messages == result.conversation.messages


async def test_stripped_reveal_marker_survives_a_boundary_the_wire_skipped() -> None:
    """The load-is-the-reveal shortcut has to read the anchored window, not just the agnostic one.

    Where the two features meet, both halves of the evidence are hidden from the provider-agnostic
    window: the boundary moves the load out of `loaded_capability_ids`, and history processing
    removes the delta that would otherwise stand in for it. Only the anchored window still holds
    the load, and only the shortcut can turn it into an answer, since nothing else discloses a
    capability's own tools.
    """
    calls = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        returns = [p for p in iter_message_parts(messages, ModelRequest, ToolReturnPart) if p.tool_name == 'secret_op']
        if returns:
            return _provider_response([make_text_response('EXECUTED').parts[0]], 'openai')
        return _provider_response([ToolCallPart(tool_name='secret_op', args={}, tool_call_id=f'c{calls}')], 'openai')

    def strip_deltas(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [
            replace(message, parts=[p for p in message.parts if not isinstance(p, ToolAvailabilityDeltaPart)])
            if isinstance(message, ModelRequest)
            else message
            for message in messages
        ]

    toolset = FunctionToolset[Any]()
    toolset.add_function(secret_op, defer_loading=True)
    guarded = Capability[Any](id='guarded', description='Guarded tools.', toolsets=[toolset], defer_loading=True)
    agent = Agent(FunctionModel(model_fn), capabilities=[guarded, ProcessHistory(strip_deltas)])

    result = await agent.run(
        'use the tool',
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='load it')]),
            ModelResponse(parts=[LoadCapabilityCallPart(args={'id': 'guarded'}, tool_call_id='l1')]),
            ModelRequest(parts=[LoadCapabilityReturnPart(content={}, tool_call_id='l1')]),
            ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['secret_op'])]),
            # Stamped by another provider, so the OpenAI request that carried this call replayed
            # the whole history and the model saw the load exchange.
            ModelResponse(parts=[CompactionPart(content='foreign', provider_name='anthropic')]),
        ],
    )

    assert result.output == 'EXECUTED'
    refusals = [str(part.content) for part in _iter_refusals(result.all_messages())]
    assert refusals == []


async def test_loaded_capability_ids_drops_ids_the_run_no_longer_registers() -> None:
    """History outlives configuration, so a load record can name a capability that is gone.

    The public sets should not promise something the run has no way to act on: nothing can look
    such an id up in `capabilities`, and `active_capability_ids` would report a capability that
    contributes nothing. Inert for the framework's own consumers, which all start from a real
    capability or a real `ToolDefinition` — which is why it needs asserting directly.
    """
    seen: list[tuple[set[str], set[str]]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return make_text_response('DONE')

    def record(ctx: RunContext[Any]) -> str:
        seen.append((set(ctx.loaded_capability_ids), set(ctx.active_capability_ids)))
        return ''

    still_here = Capability[Any](id='still-here', description='Still configured.', defer_loading=True)
    agent = Agent(FunctionModel(model_fn), capabilities=[still_here], instructions=record)

    await agent.run(
        'go',
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='load both')]),
            ModelResponse(
                parts=[
                    LoadCapabilityCallPart(args={'id': 'still-here'}, tool_call_id='l1'),
                    LoadCapabilityCallPart(args={'id': 'retired'}, tool_call_id='l2'),
                ]
            ),
            ModelRequest(
                parts=[
                    LoadCapabilityReturnPart(content={}, tool_call_id='l1'),
                    LoadCapabilityReturnPart(content={}, tool_call_id='l2'),
                ]
            ),
        ],
    )

    loaded, available = seen[0]
    assert loaded == {'still-here'}
    assert 'retired' not in available


async def test_revealed_tool_names_drops_names_the_run_no_longer_defines() -> None:
    """A reveal for a tool this run has no definition for cannot travel as reveal state.

    There is no schema to show for such a name, and every consumer already guards on membership in
    the definitions — so this asserts the field's own contract, that it is a subset of
    `function_tools`' names, rather than an observable behaviour change.
    """
    seen: list[set[str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return make_text_response('DONE')

    class RecordReveals(Capability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            seen.append(set(request_context.model_request_parameters.revealed_tool_names))
            return request_context

    toolset = FunctionToolset[Any]()
    toolset.add_function(secret_op, defer_loading=True)
    agent = Agent(FunctionModel(model_fn), toolsets=[toolset], capabilities=[RecordReveals()])

    await agent.run(
        'go',
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='search')]),
            ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['secret_op', 'tool_from_a_past_life'])]),
        ],
    )

    assert seen[0] == snapshot({'secret_op'})


def test_capability_loaded_is_a_deprecated_alias_for_capability_active() -> None:
    """The old name never meant "loaded" — it is `True` for an always-on capability nothing loaded.

    Both directions are shimmed: reading it, and passing it to the constructor, which stays accepted
    because it shipped as a real dataclass field.
    """
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), capability_active=True)

    with pytest.warns(PydanticAIDeprecationWarning, match='use `capability_active` instead'):
        assert ctx.capability_loaded is True  # pyright: ignore[reportDeprecated]

    with pytest.warns(PydanticAIDeprecationWarning, match='use `capability_active` instead'):
        constructed = RunContext[None](
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            capability_loaded=True,  # pyright: ignore[reportCallIssue]
        )
    assert constructed.capability_active is True

    # Assignment worked while this was a plain dataclass field, so a read-only property would turn
    # it into an `AttributeError` rather than a deprecation.
    with pytest.warns(PydanticAIDeprecationWarning, match='use `capability_active` instead'):
        ctx.capability_loaded = False  # pyright: ignore[reportDeprecated]
    assert ctx.capability_active is False

    # `replace()` is on the run's hot path and must not warn: the shim is a non-field keyword, so
    # `replace()` never round-trips it the way an `InitVar` would.
    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        assert replace(ctx, capability_active=True).capability_active is True


async def test_available_capability_ids_is_a_deprecated_alias_for_active_capability_ids() -> None:
    """`available` reads as "there for the loading", which is the opposite of what this set holds.

    A deferred capability the model has *not* loaded is the one genuinely available to load; the set
    holds the ones already contributing. Tools keep `available` because they have no catalog sense to
    collide with — `is_tool_available` asks "may the model call this now?".
    """
    always_on = Capability[Any](id='always-on', description='Always on.')
    deferred = Capability[Any](id='deferred', description='Deferred.', defer_loading=True)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return make_text_response('done')

    seen: list[tuple[set[str], set[str]]] = []
    deprecated_reads: list[set[str]] = []

    def record(ctx: RunContext[Any]) -> str:
        seen.append((set(ctx.active_capability_ids), set(ctx.loaded_capability_ids)))
        with pytest.warns(PydanticAIDeprecationWarning, match='use `active_capability_ids` instead'):
            deprecated_reads.append(set(ctx.available_capability_ids))  # pyright: ignore[reportDeprecated]
        return ''

    agent = Agent(FunctionModel(model_fn), capabilities=[always_on, deferred], instructions=record)
    await agent.run('go')

    active, loaded = seen[0]
    # The deferred capability is the one "available to load", and it is deliberately absent here.
    assert 'always-on' in active
    assert 'deferred' not in active
    assert loaded == set()

    # Asserted against a NON-EMPTY set: comparing the alias to the real property on a bare context
    # compares empty to empty, which a hardcoded `set()` would satisfy.
    assert deprecated_reads[0] == active
    assert 'always-on' in deprecated_reads[0]


async def test_unknown_tool_names_are_charged_when_a_capability_is_unloaded_and_the_budget_is_zero() -> None:
    """A model can't keep a run going by calling a fresh unknown name each turn: the free refusal isn't per name.

    Not a VCR test: it pins refusal retry accounting against a `FunctionModel`'s scripted tool calls, which a provider
    cassette doesn't record.
    """
    calls = 0

    def fresh_name_each_turn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[ToolCallPart(tool_name=f'bogus_{calls}', args={}, tool_call_id=f'b{calls}')])

    guarded = Capability[object](
        id='guarded', description='Guarded tools.', toolsets=[FunctionToolset([secret_op])], defer_loading=True
    )
    agent = Agent(FunctionModel(fresh_name_each_turn), capabilities=[guarded], retries=0)

    with pytest.raises(UnexpectedModelBehavior, match='exceeded max retries'):
        await agent.run('hello')
    assert calls == 1


async def test_the_free_refusal_of_unknown_tool_names_is_spent_once_per_run() -> None:
    """The free refusal is spent by the first unknown name, not once per name.

    Not a VCR test: it pins refusal retry accounting against a `FunctionModel`'s scripted tool calls, which a provider
    cassette doesn't record.
    """
    names = ['bogus_a', 'bogus_a', 'bogus_b', 'bogus_b']
    calls = 0

    def two_fresh_names_twice_each(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[ToolCallPart(tool_name=names[calls - 1], args={}, tool_call_id=f'b{calls}')])

    guarded = Capability[object](
        id='guarded', description='Guarded tools.', toolsets=[FunctionToolset([secret_op])], defer_loading=True
    )
    agent = Agent(FunctionModel(two_fresh_names_twice_each), capabilities=[guarded])

    # `bogus_a` is refused free, then charged its one retry (default budget of 1). The free refusal is spent, so
    # `bogus_b` is charged from its first refusal, and its second exceeds the budget. With one free refusal per name,
    # `bogus_b`'s first would be free too, and the run would finish.
    with pytest.raises(UnexpectedModelBehavior, match="Tool 'bogus_b' exceeded max retries count of 1"):
        await agent.run('hello')
    assert calls == 4

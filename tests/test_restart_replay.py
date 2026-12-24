"""Restarting from every boundary of a conversation reproduces the request the original run sent there.

Each scenario installs one feature that writes to, reads from or rewrites the message history, drives a reference
conversation through it, and restarts a fresh agent from every cut point with `tests/restart_replay.py`. See that
module's docstring for what a cut point is and how to add a scenario.

Not VCR tests: the claim is about what the framework rebuilds from history, before any provider adapter maps it, and
`FunctionModel` shows that request directly. A provider recording would add nothing a restart could differ in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from _pytest.mark import ParameterSet
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CompactionThreshold,
    NativeTool,
    ProcessHistory,
    ToolSearch,
)
from pydantic_ai.capabilities.compaction import CompactionRequest, CompactionResult
from pydantic_ai.exceptions import CallDeferred
from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    CompactionPart,
    DataCapabilityPart,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    OperatorSource,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionDef, FunctionModel
from pydantic_ai.native_tools import AbstractNativeTool, WebSearchTool
from pydantic_ai.native_tools._tool_search import ToolSearchTool
from pydantic_ai.output import OutputObjectDefinition
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.toolsets._deferred_capability_loader import LOAD_CAPABILITY_TOOL_NAME

from .function_model_prefix import (
    COMPACTION_REWRITES_HISTORY,
    INSTRUCTIONS_CHANGE_MID_RUN,
    TOOLS_CHANGE_MID_RUN,
)
from .restart_replay import (
    AgentFactory,
    Reference,
    SentRequest,
    Turn,
    assert_restart_reproduces_every_request,
    cuts_at_every_message,
    record_reference,
    restart_at,
)


def _returned(messages: Sequence[ModelMessage]) -> list[str]:
    """The names of the tools whose results the history holds, in order."""
    return [
        part.tool_name
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def _call(tool_name: str, call_id: str, **args: Any) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name, args, tool_call_id=call_id)])


# Plain agent: the baseline.


def _with_lookup(agent: Agent[Any, Any], result: str = 'sunny') -> Agent[Any, Any]:
    @agent.tool_plain
    def lookup(city: str) -> str:
        """Look up a city."""
        return f'{city}: {result}'

    return agent


def _plain_agent(model: FunctionModel) -> Agent[Any, Any]:
    return _with_lookup(Agent(model, instructions='Answer briefly.'))


# Instructions that change over the conversation.


def _changing_instructions_agent(model: FunctionModel) -> Agent[Any, Any]:
    agent = _plain_agent(model)

    @agent.instructions
    def tool_results_so_far(ctx: RunContext[None]) -> str:
        return f'{len(_returned(ctx.messages))} tool results so far.'

    return agent


def _run_step_instructions_agent(model: FunctionModel) -> Agent[Any, Any]:
    agent = _plain_agent(model)

    @agent.instructions
    def step(ctx: RunContext[None]) -> str:
        return f'This is step {ctx.run_step}.'

    return agent


# Deferred tool calls: one that needs approval, and one the application runs.


def _deferred_tools_agent(model: FunctionModel) -> Agent[Any, Any]:
    agent = Agent(model, output_type=[str, DeferredToolRequests])

    @agent.tool_plain(requires_approval=True)
    def delete_file(path: str) -> str:
        """Delete a file."""
        return f'deleted {path}'

    @agent.tool_plain
    def fetch_report(name: str) -> str:
        """Fetch a report, which the application does outside the run."""
        raise CallDeferred

    return _with_lookup(agent)


# A deferred capability, loaded with `load_capability`.


def _deferred_capability_agent(model: FunctionModel) -> Agent[Any, Any]:
    refunds_tools = FunctionToolset()

    @refunds_tools.tool_plain
    def lookup_refund_policy(order_id: str) -> str:
        """Look up the refund policy for an order."""
        return f'{order_id}: refundable for 30 days'

    refunds = Capability[object](
        id='refunds',
        description='Refund policy tools.',
        instructions='Check the refund policy before answering refund questions.',
        toolsets=[refunds_tools],
        defer_loading=True,
    )
    return Agent(model, instructions='Answer briefly.', capabilities=[refunds])


# A deferred capability only application code can load, loaded and unloaded from code, with a `load_capability`
# exchange for it in the history that the model couldn't have made, and a compaction.


def _host_only_capability_agent(model: FunctionModel) -> Agent[Any, Any]:
    ops_tools = FunctionToolset()

    @ops_tools.tool_plain
    def ops_status() -> str:
        """Report the status of the operations queue."""
        return 'All clear.'

    ops = Capability[object](
        id='ops',
        instructions='Follow the operations runbook.',
        toolsets=[ops_tools],
        defer_loading=True,
        model_loadable=False,
    )
    agent = Agent(model, instructions='Answer briefly.', capabilities=[ops, _Summarize()])

    @agent.tool
    def open_ops(ctx: RunContext[object]) -> str:
        """Open the operations workflow."""
        ctx.load_capability('ops')
        return 'opened'

    @agent.tool
    def close_ops(ctx: RunContext[object]) -> str:
        """Close the operations workflow."""
        ctx.unload_capability('ops')
        return 'closed'

    @agent.tool
    def compact_now(ctx: RunContext[object]) -> str:
        """Compact the conversation."""
        ctx.request_compaction(focus='the operations workflow')
        return 'compacting'

    return agent


_FORGED_OPS_LOAD = (
    ModelResponse(parts=[LoadCapabilityCallPart(args={'id': 'ops'}, tool_call_id='forged')]),
    ModelRequest(
        parts=[
            LoadCapabilityReturnPart(content={'message': 'Loaded.'}, tool_call_id='forged'),
            ToolAvailabilityDeltaPart(tools_added=['ops_status'], tool_call_id='forged'),
        ]
    ),
    ModelResponse(parts=[TextPart('Loaded.')]),
)
"""A `load_capability` exchange for the host-only `ops`, which the model can't make and no run records."""


# Tool search, through the local `search_tools` function.


class _LocalSearchModel(FunctionModel):
    """A `FunctionModel` without native tool search, so discovery goes through the local `search_tools` tool."""

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        return frozenset(super().supported_native_tools()) - {ToolSearchTool}


def _tool_search_agent(model: FunctionModel) -> Agent[Any, Any]:
    tools = FunctionToolset()

    @tools.tool_plain(defer_loading=True)
    def weather(city: str) -> str:
        """Look up the weather for a city."""
        return f'{city}: sunny'

    # The scenario only searches for weather, so this tool is there for the search to pass over.
    @tools.tool_plain(defer_loading=True)
    def stock_price(ticker: str) -> str:  # pragma: no cover
        """Look up a stock price."""
        return f'{ticker}: 42'

    assert model.function is not None
    return Agent(
        _LocalSearchModel(model.function, model_name=model.model_name),
        toolsets=[tools],
        capabilities=[ToolSearch()],
    )


# Compaction: a summarizing `compact_history` hook, triggered by a threshold and by a tool.


@dataclass
class _Summarize(AbstractCapability[Any]):
    """Compacts all but the latest exchange into a summary."""

    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
        part = CompactionPart(content=f'Summary of {len(request.messages) - 2} earlier messages.')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *request.messages[-2:]], part=part, handler='summarize'
        )


def _threshold_compaction_agent(model: FunctionModel) -> Agent[Any, Any]:
    agent = Agent(model, instructions='Answer briefly.', capabilities=[CompactionThreshold(tokens=120), _Summarize()])
    return _with_lookup(agent, 'sunny and warm, ' * 20)


def _tool_compaction_agent(model: FunctionModel) -> Agent[Any, Any]:
    agent = Agent(model, instructions='Answer briefly.', capabilities=[_Summarize()])

    @agent.tool
    def compact_now(ctx: RunContext[Any]) -> str:
        """Compact the conversation."""
        ctx.request_compaction(focus='the decisions')
        return 'compacting'

    return _with_lookup(agent)


# A history processor that only sends the latest messages.


def _history_processor_agent(model: FunctionModel) -> Agent[Any, Any]:
    def latest(messages: list[ModelMessage]) -> list[ModelMessage]:
        """The messages from the latest request that carries a user prompt on."""
        starts = [
            index
            for index, message in enumerate(messages)
            if isinstance(message, ModelRequest) and any(part.part_kind == 'user-prompt' for part in message.parts)
        ]
        return messages[starts[-1] :]

    return _with_lookup(Agent(model, instructions='Answer briefly.', capabilities=[ProcessHistory(latest)]))


# Capability parts a capability's tool enqueues into the history.


@dataclass(kw_only=True)
class ReplayNotePart(DataCapabilityPart[str], namespace='restart_replay', tag='note'):
    pass


@dataclass
class _Notes(AbstractCapability[Any]):
    """A capability with a tool that reports on its work with a capability part."""

    id: str | None = 'notes'

    def get_toolset(self) -> FunctionToolset[Any]:
        toolset = FunctionToolset[Any]()

        @toolset.tool
        def take_note(ctx: RunContext[Any], text: str) -> str:
            """Take a note."""
            ctx.enqueue(ReplayNotePart(content=f'Noted: {text}', source=OperatorSource()))
            return 'noted'

        return toolset


def _capability_parts_agent(model: FunctionModel) -> Agent[Any, Any]:
    return Agent(model, instructions='Answer briefly.', capabilities=[_Notes()])


def _defer_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = _returned(messages)
    if 'lookup' not in returned:
        return _call('lookup', 'lookup-1', city='Paris')
    if 'delete_file' not in returned:
        return ModelResponse(
            parts=[
                ToolCallPart('delete_file', {'path': '/tmp/old.txt'}, tool_call_id='delete-1'),
                ToolCallPart('fetch_report', {'name': 'weekly'}, tool_call_id='report-1'),
            ]
        )
    return ModelResponse(parts=[TextPart('done')])


def _load_and_use(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = _returned(messages)
    if LOAD_CAPABILITY_TOOL_NAME not in returned:
        return _call(LOAD_CAPABILITY_TOOL_NAME, 'load-1', id='refunds')
    if 'lookup_refund_policy' not in returned:
        return _call('lookup_refund_policy', 'refund-1', order_id='o-1')
    return ModelResponse(parts=[TextPart(f'done after {len(returned)} tool results')])


def _search_and_use(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = _returned(messages)
    if ToolSearch.function_tool_name not in returned:
        return _call(ToolSearch.function_tool_name, 'search-1', queries=['weather'])
    if 'weather' not in returned:
        return _call('weather', 'weather-1', city='Paris')
    return ModelResponse(parts=[TextPart(f'done after {len(returned)} tool results')])


def _lookups(count: int) -> FunctionDef:
    """Answer each prompt after `count` lookups, reading only the latest request, which compaction keeps."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        latest = messages[-1]
        assert isinstance(latest, ModelRequest)
        prompt = next((part for part in latest.parts if isinstance(part, UserPromptPart)), None)
        if prompt is not None:
            topic = str(prompt.content).split()[-1].strip('?.').lower()
            return _call('lookup', f'{topic}-1', city=topic)
        result = next(part for part in latest.parts if isinstance(part, ToolReturnPart))
        topic, step = result.tool_call_id.rsplit('-', 1)
        if int(step) < count:
            return _call('lookup', f'{topic}-{int(step) + 1}', city=topic)
        return ModelResponse(parts=[TextPart(f'{topic}: {result.content}')])

    return respond


def _compact_then_lookup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = _returned(messages)
    if 'compact_now' not in returned:
        return _call('compact_now', 'compact-1')
    if 'lookup' not in returned:
        return _call('lookup', 'lookup-1', city='Paris')
    return ModelResponse(parts=[TextPart('done')])


def _note_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = _returned(messages)
    if returned.count('take_note') < 2:
        return _call('take_note', f'note-{len(returned)}', text=f'note {len(returned)}')
    return ModelResponse(parts=[TextPart('done')])


_OPS_FIRST_CALLS = {'Open the ops workflow.': 'open_ops', 'Close it.': 'close_ops', 'Compact.': 'compact_now'}
_OPS_NEXT_CALLS = {'open_ops': 'ops_status', 'compact_now': 'ops_status'}


def _open_close_and_compact(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call each prompt's tool, then `ops_status` after opening and after compacting, then answer.

    Reads only the latest request, which compaction keeps.
    """
    latest = messages[-1]
    assert isinstance(latest, ModelRequest)
    # Skipping the notes the framework sends as prompts, such as one that tools are now available.
    prompts = [str(part.content) for part in latest.parts if isinstance(part, UserPromptPart)]
    prompt = next((text for text in prompts if text in _OPS_FIRST_CALLS), None)
    if prompt is not None:
        tool_name = _OPS_FIRST_CALLS[prompt]
    else:
        returned = [part.tool_name for part in latest.parts if isinstance(part, ToolReturnPart)]
        tool_name = _OPS_NEXT_CALLS.get(returned[-1]) if returned else None
    if tool_name is None:
        return ModelResponse(parts=[TextPart('done')])
    return _call(tool_name, f'{tool_name}-{len(messages)}')


def _parts(messages: Sequence[ModelMessage]) -> list[ModelRequestPart | ModelResponsePart]:
    return [part for message in messages for part in message.parts]


def _prompts(messages: Sequence[ModelMessage]) -> list[str]:
    return [str(part.content) for part in _parts(messages) if isinstance(part, UserPromptPart)]


def _sent_instructions(reference: Reference) -> set[str | None]:
    return {request.instructions for request in reference.requests}


@dataclass
class Scenario:
    """A feature that touches the history, and a reference conversation that drives the model through it."""

    id: str
    make_agent: AgentFactory
    respond: FunctionDef
    turns: list[Turn | str]
    exercised: Callable[[Reference], bool]
    """Whether the reference conversation went through the feature, so a scenario can't silently stop testing it."""
    marks: list[pytest.MarkDecorator] = field(default_factory=list[pytest.MarkDecorator])

    def param(self) -> ParameterSet:
        return pytest.param(self, id=self.id, marks=self.marks)


SCENARIOS = [
    Scenario(
        'plain',
        _plain_agent,
        _lookups(1),
        ['Weather in Paris?', 'And in Rome?', Turn(prompt='Start over: Berlin?', fork_at=4)],
        exercised=lambda reference: _prompts(reference.history) == ['Weather in Paris?', 'Start over: Berlin?'],
    ),
    Scenario(
        'instructions-from-history',
        _changing_instructions_agent,
        _lookups(2),
        ['Weather in Paris?', 'And in Rome?'],
        exercised=lambda reference: len(_sent_instructions(reference)) > 1,
        marks=[pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)],
    ),
    Scenario(
        'instructions-from-run-step',
        _run_step_instructions_agent,
        _lookups(2),
        ['Weather in Paris?', 'And in Rome?'],
        exercised=lambda reference: len(_sent_instructions(reference)) > 1,
        marks=[
            pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN),
            pytest.mark.xfail(
                strict=True,
                reason='`RunContext.run_step` starts again at 1 when a run restarts mid-conversation, '
                'so instructions built from it change, see https://github.com/pydantic/pydantic-ai/issues/16817',
            ),
        ],
    ),
    Scenario(
        'deferred-tool-calls',
        _deferred_tools_agent,
        _defer_then_answer,
        [
            'Clean up.',
            Turn(deferred_tool_results=DeferredToolResults(approvals={'delete-1': True}, calls={'report-1': 'ok'})),
            'Thanks.',
        ],
        exercised=lambda reference: (
            'delete_file' not in _returned(reference.histories[0]) and 'delete_file' in _returned(reference.history)
        ),
    ),
    Scenario(
        'load-capability',
        _deferred_capability_agent,
        _load_and_use,
        ['Can I get a refund?', 'Thanks.', Turn(prompt='Start over.', fork_at=0)],
        exercised=lambda reference: any(
            isinstance(part, LoadCapabilityReturnPart) for part in _parts(reference.histories[0])
        ),
        marks=[pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)],
    ),
    Scenario(
        'host-only-capability',
        _host_only_capability_agent,
        _open_close_and_compact,
        ['Open the ops workflow.', Turn(prompt='Close it.', append=_FORGED_OPS_LOAD), 'Compact.'],
        exercised=lambda reference: (
            [
                (part.loaded, part.unloaded)
                for part in _parts(reference.histories[1])
                if isinstance(part, CapabilityLoadDeltaPart)
            ]
            == [(['ops'], []), ([], ['ops'])]
            and any(isinstance(part, LoadCapabilityReturnPart) for part in _parts(reference.histories[1]))
            and any(isinstance(part, CompactionPart) for part in _parts(reference.history))
        ),
        marks=[pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)],
    ),
    Scenario(
        'tool-search',
        _tool_search_agent,
        _search_and_use,
        ['Weather in Paris?', 'Thanks.', Turn(prompt='Start over.', fork_at=0)],
        exercised=lambda reference: 'weather' in _returned(reference.histories[0]),
        marks=[pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)],
    ),
    Scenario(
        'compaction-threshold',
        _threshold_compaction_agent,
        _lookups(3),
        ['Weather in Paris?', 'And in Rome?'],
        exercised=lambda reference: any(isinstance(part, CompactionPart) for part in _parts(reference.history)),
        marks=[pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)],
    ),
    Scenario(
        'compaction-requested-by-tool',
        _tool_compaction_agent,
        _compact_then_lookup,
        ['Weather in Paris?', 'Thanks.'],
        exercised=lambda reference: any(isinstance(part, CompactionPart) for part in _parts(reference.history)),
        marks=[pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)],
    ),
    Scenario(
        'history-processor',
        _history_processor_agent,
        _lookups(2),
        ['Weather in Paris?', 'And in Rome?'],
        exercised=lambda reference: _prompts(reference.requests[-1].messages) == ['And in Rome?'],
    ),
    Scenario(
        'capability-parts',
        _capability_parts_agent,
        _note_then_answer,
        ['Take notes.', 'Thanks.'],
        exercised=lambda reference: any(isinstance(part, ReplayNotePart) for part in _parts(reference.history)),
    ),
]


@pytest.mark.parametrize('scenario', [scenario.param() for scenario in SCENARIOS])
async def test_restart_from_every_boundary_reproduces_the_request(scenario: Scenario):
    """A fresh agent restarted from any cut point sends the request the original run sent there."""
    reference = await assert_restart_reproduces_every_request(scenario.make_agent, scenario.respond, scenario.turns)
    assert scenario.exercised(reference)


def test_a_cut_after_a_suspended_response_is_continued_without_a_prompt():
    """A suspended response expects a continuation, so its cut gets no new prompt, unlike a finished one."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hello.')]),
        ModelResponse(parts=[TextPart('Thinking')], state='suspended'),
    ]
    [_, suspended] = cuts_at_every_message(history)
    assert suspended.prompt is None
    finished = cuts_at_every_message([history[0], ModelResponse(parts=[TextPart('Done.')])])
    assert finished[-1].prompt == 'restart'


async def test_a_restart_that_differs_names_the_cut_and_shows_a_diff():
    """The failure output names each cut whose restart sent another request, with a diff of the two."""
    built = 0

    def counting_agent(model: FunctionModel) -> Agent[Any, Any]:
        nonlocal built
        built += 1
        return Agent(model, instructions=f'Agent number {built}.')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('hi')])

    with pytest.raises(AssertionError) as error:
        await assert_restart_reproduces_every_request(counting_agent, respond, ['Hello.'])
    assert str(error.value) == snapshot("""\
2 of 2 restarts sent a different request than the original run:

turn 1 ('Hello.'), request 1: from the history before it with the turn input:
--- original run
+++ restart
@@ -1,12 +1,12 @@
 {
   "allow_text_output": true,
   "function_tools": [],
-  "instructions": "Agent number 1.",
+  "instructions": "Agent number 2.",
   "messages": [
     {
       "conversation_id": "<conversation_id>",
-      "instructions": "Agent number 1.",
+      "instructions": "Agent number 2.",
       "kind": "request",
       "metadata": null,
       "parts": [
         {

turn 1 ('Hello.'), request 1: from the stored request:
--- original run
+++ restart
@@ -1,12 +1,12 @@
 {
   "allow_text_output": true,
   "function_tools": [],
-  "instructions": "Agent number 1.",
+  "instructions": "Agent number 3.",
   "messages": [
     {
       "conversation_id": "<conversation_id>",
-      "instructions": "Agent number 1.",
+      "instructions": "Agent number 3.",
       "kind": "request",
       "metadata": null,
       "parts": [
         {\
""")


def test_comparison_only_ignores_the_fields_a_run_stamps_afresh():
    """A `timestamp` or `run_id` in a tool schema or in the data of a part is part of the request the model sees."""

    def request(*, schema_value: int, content_value: int, run_id: str = 'run-a') -> SentRequest:
        schema = {'type': 'object', 'properties': {'timestamp': {'type': 'string', 'minLength': schema_value}}}
        return SentRequest(
            messages=[
                ModelRequest(
                    parts=[ToolReturnPart('lookup', {'run_id': content_value}, tool_call_id='c1')], run_id=run_id
                )
            ],
            function_tools=[ToolDefinition(name='lookup', parameters_json_schema=schema)],
            output_tools=[],
            instructions=None,
        )

    base = request(schema_value=1, content_value=1)
    assert base.comparable() == request(schema_value=1, content_value=1).comparable()
    assert base.comparable() != request(schema_value=2, content_value=1).comparable()
    assert base.comparable() != request(schema_value=1, content_value=2).comparable()
    assert base.comparable() == request(schema_value=1, content_value=1, run_id='run-b').comparable()


async def test_cuts_at_every_message_restart_with_a_custom_check():
    """Without a reference run, a history is cut after every message and each restart is checked by the caller."""
    agent = _plain_agent(FunctionModel(_lookups(1)))
    history = (await agent.run('Weather in Paris?')).all_messages()

    def without_lookup(model: FunctionModel) -> Agent[Any, Any]:
        return Agent(model, instructions='Answer briefly.')

    cuts = cuts_at_every_message(history)
    assert [(cut.name, cut.prompt) for cut in cuts] == [
        ('cut after message 1 (a request)', None),
        ('cut after message 2 (a response)', None),
        ('cut after message 3 (a request)', None),
        ('cut after message 4 (a response)', 'restart'),
    ]
    for cut in cuts[2:]:
        restart = await restart_at(cut, without_lookup)
        assert 'lookup' not in restart.request.tool_names, cut.name


async def test_a_restart_that_loses_a_native_tool_or_changes_a_setting_is_detected():
    """The request records the native tools, output mode and model settings, not only the function tools."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('hi')])

    def agent_without(native: bool, temperature: float) -> AgentFactory:
        def make(model: FunctionModel) -> Agent[Any, Any]:
            return Agent(
                model,
                capabilities=[NativeTool(WebSearchTool())] if native else [],
                model_settings={'temperature': temperature},
            )

        return make

    reference = await record_reference(agent_without(True, 0.5), respond, ['Hello.'])
    cut = reference.cuts[0]
    assert cut.expected is not None
    assert cut.expected.native_tools == [WebSearchTool()]
    assert (await restart_at(cut, agent_without(True, 0.5))).request.comparable() == cut.expected.comparable()
    assert (await restart_at(cut, agent_without(False, 0.5))).request.comparable() != cut.expected.comparable()
    assert (await restart_at(cut, agent_without(True, 0.9))).request.comparable() != cut.expected.comparable()
    assert cut.expected.output_mode == snapshot('text')
    assert replace(cut.expected, output_mode='tool').comparable() != cut.expected.comparable()
    assert cut.expected.output_object is None
    schema = OutputObjectDefinition(json_schema={'type': 'object'})
    assert replace(cut.expected, output_object=schema).comparable() != cut.expected.comparable()

"""Loading and unloading deferred capabilities from the application: `AgentRun.load_capability` and `unload_capability`.

These public API tests use `FunctionModel` rather than VCR: they script the model's calls around changes the application
makes between steps, before the first step, and from another thread while a step runs, and inspect the history, the
requests and which calls a loaded capability's tool hooks see.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TypeVar

import pytest
from pydantic import JsonValue

from pydantic_ai import Agent, CallToolsNode, ModelRequestNode, RetryModelRequest, RunContext
from pydantic_ai._run_durability import RunDurability
from pydantic_ai.agent import AgentRun
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CombinedCapability,
    SelectModel,
    ValidatedToolArgs,
)
from pydantic_ai.durable_exec._workspace import RejectWorkspaceInContainer
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ModelRetry, UserError
from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnContent,
    ToolReturnPart,
    UserPromptPart,
    sanitize_messages,
)
from pydantic_ai.models import ModelRequestContext, ModelSelectionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ExternalToolset, FunctionToolset
from pydantic_graph import End

from .durable_exec.test_durable_unit_side_effects import JournalDurability
from .restart_replay import MODEL_NAME, Cut, SentRequest, Turn, assert_restart_reproduces_every_request, restart_at

T = TypeVar('T')

_RULES = 'Check every call before it runs.'
_REFUSAL = "The application changed the active capabilities, so this call wasn't run. Call it again."


@dataclass
class Guard(AbstractCapability[None]):
    """A deferred capability with instructions, a `prepare_tools` and a `before_tool_execute`, which logs both."""

    seen: list[str] = field(default_factory=list[str])
    """The ids of the calls `before_tool_execute` saw."""
    prepared_steps: list[int] = field(default_factory=list[int])
    """The run steps `prepare_tools` ran for."""

    def get_instructions(self) -> str:
        return _RULES

    async def prepare_tools(self, ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        self.prepared_steps.append(ctx.run_step)
        return tool_defs

    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        self.seen.append(call.tool_call_id)
        return args


def _guard(*, model_loadable: bool = False) -> Guard:
    guard = Guard(id='guard', description='Guards tool calls.', defer_loading=True)
    guard.model_loadable = model_loadable
    return guard


@dataclass
class Model:
    """A model that answers each request with the next response in `script`, then with text, and records requests."""

    script: list[list[ToolCallPart]] = field(default_factory=list[list[ToolCallPart]])
    seen: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])
    """The messages each request sent the model."""
    on_request: Callable[[int], None] | None = None
    """Called with each request's index while the model answers it, as an application thread would act meanwhile."""

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        index = len(self.seen)
        self.seen.append(messages)
        if self.on_request is not None:
            self.on_request(index)
        if index < len(self.script):
            return ModelResponse(parts=list(self.script[index]))
        return ModelResponse(parts=[TextPart('Done.')])


def _call(tool_name: str, tool_call_id: str) -> ToolCallPart:
    return ToolCallPart(tool_name, {}, tool_call_id=tool_call_id)


def _texts(messages: list[ModelMessage]) -> list[str]:
    """The text of each system and user prompt part `messages` sent the model."""
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, SystemPromptPart | UserPromptPart)
    ]


def _states_rules(messages: list[ModelMessage]) -> bool:
    return any(_RULES in text for text in _texts(messages))


def _records(messages: list[ModelMessage]) -> list[CapabilityLoadDeltaPart]:
    return [part for message in messages for part in message.parts if isinstance(part, CapabilityLoadDeltaPart)]


def _is_pause_record(message: ModelMessage) -> bool:
    return (
        isinstance(message, ModelRequest)
        and (message.metadata or {}).get('__pydantic_ai__', {}).get('deferred_pause') is True
    )


def _returns(messages: list[ModelMessage]) -> dict[str, ToolReturnContent]:
    """The content of each tool return in `messages`, by tool call id, a refusal's included."""
    return {
        part.tool_call_id: part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }


def _in_thread(action: Callable[[], T]) -> T:
    """Run `action` in another thread, as an application's UI thread would, and return what it returned."""
    results: list[T] = []
    thread = threading.Thread(target=lambda: results.append(action()))
    thread.start()
    thread.join()
    return results[0]


def _agent(model: Model, *capabilities: AbstractCapability[None]) -> Agent[None, str]:
    agent = Agent(FunctionModel(model), deps_type=type(None), capabilities=list(capabilities))

    @agent.tool_plain
    def work() -> str:
        """Do some work."""
        return 'Worked.'

    return agent


async def test_a_load_between_steps_applies_on_the_next_request() -> None:
    """A load between two steps of `iter()` is recorded on the next request, which states the capability's instructions."""
    guard = _guard()
    model = Model([[_call('work', 'c1')]])
    async with _agent(model, guard).iter('Hello') as run:
        node = run.next_node
        while not isinstance(node, CallToolsNode):
            assert not isinstance(node, End)
            node = await run.next(node)
        node = await run.next(node)
        assert isinstance(node, ModelRequestNode)
        assert run.load_capability('guard') is True
        # Already queued.
        assert run.load_capability('guard') is False
        node = await run.next(node)
        # Loaded at the boundary the second request crossed.
        assert run.load_capability('guard') is False
        async for _ in run:
            pass

    assert [_states_rules(messages) for messages in model.seen] == [False, True]
    assert guard.prepared_steps == [2]
    # The call ran before the load, so the capability's hook never saw it.
    assert guard.seen == []
    messages = run.all_messages()
    assert [type(message).__name__ for message in messages] == [
        'ModelRequest',
        'ModelResponse',
        'ModelRequest',
        'ModelResponse',
    ]
    second_request = messages[2]
    assert isinstance(second_request, ModelRequest)
    assert [type(part).__name__ for part in second_request.parts][:2] == ['ToolReturnPart', 'CapabilityLoadDeltaPart']
    assert not _is_pause_record(second_request)


async def test_an_unload_between_steps_undoes_the_model_load_of_the_step_before() -> None:
    """The model's load counts once the step that made it ends, so an unload at the next `ModelRequestNode` applies.

    Its `load_capability` result only reaches history with the next request, which the application acts before.
    """
    guard = _guard(model_loadable=True)
    model = Model([[ToolCallPart('load_capability', {'id': 'guard'}, tool_call_id='load')], [_call('work', 'c1')]])
    async with _agent(model, guard).iter('Hello') as run:
        node = run.next_node
        while not isinstance(node, CallToolsNode):
            assert not isinstance(node, End)
            node = await run.next(node)
        node = await run.next(node)
        assert isinstance(node, ModelRequestNode)
        # Loaded by the model's call in the step that just ended.
        assert run.load_capability('guard') is False
        assert run.unload_capability('guard') is True
        async for _ in run:
            pass

    assert [part.unloaded for part in _records(run.all_messages())] == [['guard']]
    # Not stated on the request the unload rides along with, nor after it, and its hook never sees the next call.
    assert [_states_rules(messages) for messages in model.seen] == [False, False, False]
    assert guard.seen == []
    assert _returns(run.all_messages())['c1'] == 'Worked.'


async def test_a_load_before_the_first_step_applies_on_the_first_request() -> None:
    guard = _guard()
    model = Model()
    async with _agent(model, guard).iter('Hello') as run:
        assert run.load_capability(guard) is True
        async for _ in run:
            pass

    assert [_states_rules(messages) for messages in model.seen] == [True]
    assert _records(run.all_messages()) == [CapabilityLoadDeltaPart(loaded=['guard'])]


async def test_a_load_from_another_thread_while_the_model_answers_guards_the_calls_it_answers_with() -> None:
    """A load made while the model request runs is recorded before the response's calls run, which the hook then sees."""
    guard = _guard()
    holder: dict[str, AgentRun[None, str]] = {}
    queued: list[bool] = []

    def load_once(index: int) -> None:
        if index == 0:
            queued.append(_in_thread(lambda: holder['run'].load_capability('guard')))

    model = Model([[_call('work', 'c1')]], on_request=load_once)
    async with _agent(model, guard).iter('Hello') as run:
        holder['run'] = run
        async for _ in run:
            pass

    assert queued == [True]
    assert guard.seen == ['c1']
    messages = run.all_messages()
    # Recorded right after the response, as part of the pause, ahead of the request holding the call's result.
    assert _is_pause_record(messages[2])
    assert _records([messages[2]]) == [CapabilityLoadDeltaPart(loaded=['guard'])]
    assert _returns(messages) == {'c1': 'Worked.'}
    # On the wire the two requests merge, with the call's result first, and the next request states the instructions.
    sent = model.seen[1][-1]
    assert isinstance(sent.parts[0], ToolReturnPart)
    assert [_states_rules(messages) for messages in model.seen] == [False, True]


async def test_a_load_queued_while_calls_run_refuses_the_calls_that_have_not_started() -> None:
    """The running call finishes, the next one is refused, and the model's call again runs under the loaded guard."""
    guard = _guard()
    holder: dict[str, AgentRun[None, str]] = {}
    second_runs: list[str] = []
    model = Model([[_call('first', 'c1'), _call('second', 'c2')], [_call('second', 'c3')]])
    agent = _agent(model, guard)

    @agent.tool_plain(sequential=True)
    def first() -> str:
        """Run first."""
        assert holder['run'].load_capability('guard') is True
        return 'First done.'

    @agent.tool_plain(sequential=True)
    def second() -> str:
        """Run second."""
        second_runs.append('ran')
        return 'Second done.'

    async with agent.iter('Hello') as run:
        holder['run'] = run
        async for _ in run:
            pass

    returns = _returns(run.all_messages())
    assert returns['c1'] == 'First done.'
    assert _REFUSAL in str(returns['c2'])
    refusal = next(
        part
        for message in run.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_call_id == 'c2'
    )
    # The call never reached the tool or its hooks, so it's recorded as unavailable, not as the tool's own retry.
    assert refusal.retry is not None and refusal.retry.cause == 'unavailable_tool'
    assert returns['c3'] == 'Second done.'
    assert second_runs == ['ran']
    # Only the call made again ran under the guard, which the request that followed the refusal loaded.
    assert guard.seen == ['c3']
    assert [_states_rules(messages) for messages in model.seen] == [False, True, True]
    assert run.result is not None and run.result.output == 'Done.'


async def test_a_nested_call_dispatched_raw_after_a_load_is_refused_with_the_raw_error() -> None:
    """A sandboxed dispatcher's nested call, made after the application loaded a capability, gets the refusal raised."""
    guard = _guard()
    holder: dict[str, AgentRun[None, str]] = {}
    model = Model([[_call('dispatch', 'c1')]])
    agent = _agent(model, guard)

    @agent.tool
    async def dispatch(ctx: RunContext[None]) -> str:
        """Dispatch a nested call, as code mode does."""
        assert holder['run'].load_capability('guard') is True
        assert ctx.tool_manager is not None
        with pytest.raises(ModelRetry) as exc_info:
            await ctx.tool_manager.handle_call(_call('work', 'inner'), wrap_validation_errors=False)
        return str(exc_info.value)

    async with agent.iter('Hello') as run:
        holder['run'] = run
        async for _ in run:
            pass

    # Raised as is, for the dispatcher to surface, rather than turned into a retry of the outer call.
    assert _returns(run.all_messages())['c1'] == _REFUSAL
    assert guard.seen == []


async def test_a_refused_call_does_not_use_up_the_tools_retries() -> None:
    """The refusal isn't the call's fault, so a tool with no retries left is still asked for again."""
    guard = _guard()
    holder: dict[str, AgentRun[None, str]] = {}
    model = Model([[_call('first', 'c1'), _call('second', 'c2')], [_call('second', 'c3')]])
    agent = _agent(model, guard)

    @agent.tool_plain(sequential=True)
    def first() -> str:
        """Run first."""
        holder['run'].load_capability('guard')
        return 'First done.'

    @agent.tool_plain(sequential=True, retries=0)
    def second() -> str:
        """Run second."""
        return 'Second done.'

    async with agent.iter('Hello') as run:
        holder['run'] = run
        async for _ in run:
            pass

    assert _returns(run.all_messages())['c3'] == 'Second done.'


@pytest.mark.parametrize('kind', ['external', 'unapproved'])
async def test_an_unload_queued_while_calls_run_refuses_the_deferred_calls_of_the_response(kind: str) -> None:
    """A call to an external or approval tool of a capability unloaded while calls run isn't handed to the application."""
    if kind == 'external':
        toolset: AbstractToolset[None] = ExternalToolset([ToolDefinition(name='ext_op', kind='external')])
    else:
        function_toolset = FunctionToolset[None]()

        # Never called: the call is refused.
        @function_toolset.tool_plain(requires_approval=True)
        def ext_op() -> str:  # pragma: no cover
            return 'Done externally.'

        toolset = function_toolset
    ext = Capability[None](id='ext', description='External tools.', toolsets=[toolset], defer_loading=True)
    holder: dict[str, AgentRun[None, str | DeferredToolRequests]] = {}
    model = Model([[_call('work', 'c1'), _call('ext_op', 'c2')]])
    agent = Agent[None, str | DeferredToolRequests](
        FunctionModel(model), deps_type=type(None), output_type=[str, DeferredToolRequests], capabilities=[ext]
    )

    @agent.tool_plain
    def work() -> str:
        """Do some work."""
        assert holder['run'].unload_capability('ext', reloadable=False) is True
        return 'Worked.'

    async with agent.iter('Hello') as run:
        holder['run'] = run
        assert run.load_capability('ext') is True
        async for _ in run:
            pass

    returns = _returns(run.all_messages())
    assert returns['c1'] == 'Worked.'
    refusal = next(
        part
        for message in run.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_call_id == 'c2'
    )
    # Refused as a function tool's call would be, rather than left for the application to resolve.
    assert _REFUSAL in str(refusal.content)
    assert refusal.retry is not None and refusal.retry.cause == 'unavailable_tool'
    assert run.result is not None and run.result.output == 'Done.'


@pytest.mark.parametrize('deferral', [ApprovalRequired, CallDeferred])
async def test_an_unload_queued_while_calls_run_refuses_a_call_its_args_validator_defers(
    deferral: type[ApprovalRequired | CallDeferred],
) -> None:
    """A call whose `args_validator` defers it, to a tool of a capability unloaded while calls run, is refused too."""
    toolset = FunctionToolset[None]()

    def defer(ctx: RunContext[None]) -> None:
        raise deferral()

    # Never called: the call is refused. Sequential, so it starts only once `work` has unloaded the capability.
    @toolset.tool_plain(args_validator=defer, sequential=True)
    def gated() -> str:  # pragma: no cover
        return 'Gated done.'

    cap = Capability[None](id='cap', description='Gated tools.', toolsets=[toolset], defer_loading=True)
    holder: dict[str, AgentRun[None, str | DeferredToolRequests]] = {}
    model = Model([[_call('work', 'c1'), _call('gated', 'c2')]])
    agent = Agent[None, str | DeferredToolRequests](
        FunctionModel(model), deps_type=type(None), output_type=[str, DeferredToolRequests], capabilities=[cap]
    )

    @agent.tool_plain(sequential=True)
    def work() -> str:
        """Do some work."""
        assert holder['run'].unload_capability('cap', reloadable=False) is True
        return 'Worked.'

    async with agent.iter('Hello') as run:
        holder['run'] = run
        assert run.load_capability('cap') is True
        async for _ in run:
            pass

    returns = _returns(run.all_messages())
    assert returns['c1'] == 'Worked.'
    refusal = next(
        part
        for message in run.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_call_id == 'c2'
    )
    # Refused rather than handed to the application in `DeferredToolRequests`.
    assert _REFUSAL in str(refusal.content)
    assert refusal.retry is not None and refusal.retry.cause == 'unavailable_tool'
    assert run.result is not None and run.result.output == 'Done.'


@dataclass
class _Loader(AbstractCapability[None]):
    """Loads `guard` from `before_run` when `switch['on']`, unless the application unloaded it since."""

    switch: dict[str, bool] = field(default_factory=dict[str, bool])

    async def before_run(self, ctx: RunContext[None]) -> None:
        if self.switch.get('on') and 'guard' not in ctx.unloaded_capability_ids:
            ctx.load_capability('guard')


def _plain_agent(model: Model, guard: Guard, switch: dict[str, bool]) -> Agent[None, str | DeferredToolRequests]:
    agent = Agent[None, str | DeferredToolRequests](
        FunctionModel(model),
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[guard, _Loader(switch=switch)],
    )

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        """Delete everything."""
        return 'Deleted.'

    @agent.tool_plain
    def work() -> str:
        """Do some work."""
        return 'Worked.'

    return agent


async def test_a_load_from_before_run_reaches_calls_resumed_with_deferred_tool_results() -> None:
    guard = _guard()
    switch = {'on': False}
    model = Model([[_call('delete', 'c1')]])
    agent = _plain_agent(model, guard, switch)
    paused = await agent.run('Delete it')
    assert isinstance(paused.output, DeferredToolRequests)

    switch['on'] = True
    result = await agent.run(
        message_history=paused.all_messages(), deferred_tool_results=DeferredToolResults(approvals={'c1': True})
    )

    assert guard.seen == ['c1']
    messages = result.new_messages()
    assert _is_pause_record(messages[0])
    assert _records([messages[0]]) == [CapabilityLoadDeltaPart(loaded=['guard'])]
    assert _returns(messages) == {'c1': 'Deleted.'}
    assert _states_rules(model.seen[-1])


async def test_a_run_recorded_before_resumed_calls_saw_before_run_loads_replays_that_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A durable run recorded before the load was taken ahead of the resumed calls left it for the first request.

    Its next recorded units are the calls', so the patch is asked, and on `False` the call runs without the guard, which
    loads with the first request as it did then.
    """
    guard = _guard()
    switch = {'on': False}
    model = Model([[_call('delete', 'c1')]])
    agent = _plain_agent(model, guard, switch)
    paused = await agent.run('Delete it')
    assert isinstance(paused.output, DeferredToolRequests)
    asked: list[str] = []

    async def patched(durability: RunDurability, patch_id: str) -> bool:
        asked.append(patch_id)
        return False

    monkeypatch.setattr(RunDurability, '_patched', patched)
    switch['on'] = True
    result = await agent.run(
        message_history=paused.all_messages(), deferred_tool_results=DeferredToolResults(approvals={'c1': True})
    )

    assert asked == ['pydantic_ai:resumed_calls_see_capability_changes']
    assert guard.seen == []
    messages = result.new_messages()
    assert not _is_pause_record(messages[0])
    assert _records(messages) == [CapabilityLoadDeltaPart(loaded=['guard'])]
    assert _returns(messages) == {'c1': 'Deleted.'}
    assert _states_rules(model.seen[-1])


@dataclass
class _LoggingGuard(Guard):
    """A `Guard` that logs when it's deactivated, into a log the tools of its agent write to too."""

    log: list[str] = field(default_factory=list[str])

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        self.log.append('deactivate')


@dataclass
class _Unloader(AbstractCapability[None]):
    """Unloads `guard` and loads `notes` from `before_run` when `switch['off']`."""

    switch: dict[str, bool] = field(default_factory=dict[str, bool])

    async def before_run(self, ctx: RunContext[None]) -> None:
        if self.switch.get('off'):
            ctx.unload_capability('guard')
            ctx.load_capability('notes')


@pytest.mark.parametrize('recorded_patched', [True, False])
async def test_a_before_run_unload_ahead_of_resumed_calls_is_recorded_in_either_history(
    monkeypatch: pytest.MonkeyPatch, recorded_patched: bool
) -> None:
    """A `before_run` unload is recorded ahead of the resumed calls with or without the patch; only the load moves.

    The resumed run activates its capabilities after recording them, so the unloaded guard is never activated in it,
    and nothing deactivates it there on either path: the call runs, and `on_deactivate` never fires.
    """
    guard = _LoggingGuard(id='guard', description='Guards tool calls.', defer_loading=True)
    guard.model_loadable = False
    switch = {'on': True, 'off': False}
    model = Model([[_call('delete', 'c1')]])
    agent = Agent[None, str | DeferredToolRequests](
        FunctionModel(model),
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[
            guard,
            Capability[None](id='notes', description='Notes.', defer_loading=True),
            _Loader(switch=switch),
            _Unloader(switch=switch),
        ],
    )

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        """Delete everything."""
        guard.log.append('call')
        return 'Deleted.'

    paused = await agent.run('Delete it')
    assert isinstance(paused.output, DeferredToolRequests)
    asked: list[str] = []

    async def patched(durability: RunDurability, patch_id: str) -> bool:
        asked.append(patch_id)
        return recorded_patched

    monkeypatch.setattr(RunDurability, '_patched', patched)
    guard.log.clear()
    switch.update(on=False, off=True)
    result = await agent.run(
        message_history=paused.all_messages(), deferred_tool_results=DeferredToolResults(approvals={'c1': True})
    )

    assert asked == ['pydantic_ai:resumed_calls_see_capability_changes']
    messages = result.new_messages()
    assert _is_pause_record(messages[0])
    ahead = [(part.loaded, part.unloaded) for part in _records([messages[0]])]
    if recorded_patched:
        assert ahead == [([], ['guard']), (['notes'], [])]
    else:
        assert ahead == [([], ['guard'])]
        assert [(part.loaded, part.unloaded) for part in _records(messages[1:])] == [(['notes'], [])]
    assert _returns(messages) == {'c1': 'Deleted.'}
    assert guard.log == ['call']


async def test_a_load_from_before_run_reaches_the_calls_of_a_resumed_pause() -> None:
    """A run that paused with one call answered and one deferred runs the deferred one again under the loaded guard."""
    guard = _guard()
    switch = {'on': False}
    model = Model([[_call('work', 'c1'), _call('flaky', 'c2')]])
    agent = _plain_agent(model, guard, switch)
    deferrals: list[str] = []

    @agent.tool_plain
    def flaky() -> str:
        """Defer the first time."""
        if not deferrals:
            deferrals.append('deferred')
            raise CallDeferred
        return 'Flaky done.'

    paused = await agent.run('Do it')
    assert isinstance(paused.output, DeferredToolRequests)
    assert guard.seen == []

    switch['on'] = True
    result = await agent.run(message_history=paused.all_messages())

    assert guard.seen == ['c2']
    assert _returns(result.all_messages()) == {'c1': 'Worked.', 'c2': 'Flaky done.'}
    assert _is_pause_record(result.new_messages()[0])


@pytest.mark.parametrize('source', ['before_run', 'agent_run'])
async def test_a_load_before_the_first_step_reaches_the_calls_of_a_trailing_response(source: str) -> None:
    guard = _guard()
    switch = {'on': source == 'before_run'}
    model = Model()
    agent = _plain_agent(model, guard, switch)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hello')]),
        ModelResponse(parts=[_call('work', 'c1')]),
    ]
    async with agent.iter(message_history=history) as run:
        if source == 'agent_run':
            assert run.load_capability('guard') is True
        async for _ in run:
            pass

    assert guard.seen == ['c1']
    new = run.new_messages()
    assert _is_pause_record(new[0])
    assert _records([new[0]]) == [CapabilityLoadDeltaPart(loaded=['guard'])]


async def test_a_load_reaches_the_calls_of_a_suspended_response_continuation() -> None:
    """A continuation of a suspended response sends no new request, so its calls are guarded where they run."""
    guard = _guard()
    model = Model([[_call('work', 'c1')]])
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hello')]),
        ModelResponse(parts=[TextPart('Thinking...')], state='suspended'),
    ]
    async with _agent(model, guard).iter(message_history=history) as run:
        assert run.load_capability('guard') is True
        async for _ in run:
            pass

    assert guard.seen == ['c1']
    assert _records(run.all_messages()) == [CapabilityLoadDeltaPart(loaded=['guard'])]


async def test_an_unload_from_another_thread_refuses_the_calls_the_model_answers_with() -> None:
    """An unload made while the model answers takes the capability's tool away before the call to it runs."""
    holder: dict[str, AgentRun[None, str]] = {}

    def ops_status() -> str:
        """Report the operations status."""
        return 'All clear.'  # pragma: no cover

    ops = Capability[None](id='ops', instructions='Ops.', tools=[ops_status], defer_loading=True, model_loadable=False)
    unloaded: list[bool] = []

    def unload_on_second(index: int) -> None:
        if index == 1:
            unloaded.append(_in_thread(lambda: holder['run'].unload_capability('ops')))

    model = Model([[_call('work', 'c1')], [_call('ops_status', 'c2')]], on_request=unload_on_second)
    async with _agent(model, ops).iter('Hello') as run:
        holder['run'] = run
        assert run.load_capability('ops') is True
        async for _ in run:
            pass

    assert unloaded == [True]
    returns = _returns(run.all_messages())
    assert 'All clear.' not in str(returns['c2'])
    # A capability only the application can load is never reloadable by the model.
    assert _records(run.all_messages())[-1].unloaded == ['ops']
    assert _records(run.all_messages())[-1].reloadable is False


async def test_a_load_and_unload_before_a_boundary_cancel_out() -> None:
    guard = _guard()
    model = Model()
    async with _agent(model, guard).iter('Hello') as run:
        assert run.load_capability('guard') is True
        assert run.unload_capability('guard') is True
        # Nothing left to unload.
        assert run.unload_capability('guard') is False
        async for _ in run:
            pass

    assert _records(run.all_messages()) == []
    assert [_states_rules(messages) for messages in model.seen] == [False]


async def test_an_unload_and_load_before_a_boundary_cancel_out() -> None:
    guard = _guard()
    model = Model([[_call('work', 'c1')]])
    async with _agent(model, guard).iter('Hello') as run:
        run.load_capability('guard')
        node = run.next_node
        while not isinstance(node, CallToolsNode):
            assert not isinstance(node, End)
            node = await run.next(node)
        assert run.unload_capability('guard') is True
        assert run.load_capability('guard') is True
        async for _ in run:
            pass

    assert _records(run.all_messages()) == [CapabilityLoadDeltaPart(loaded=['guard'])]
    assert guard.seen == ['c1']


@pytest.mark.parametrize('unload', [True, False], ids=['unload-while-load-recorded', 'load-while-unload-recorded'])
async def test_a_change_while_the_step_records_the_opposite_one_is_queued(unload: bool) -> None:
    """A change the application makes after the step took its opposite change, but before recording it, is queued.

    The model selector runs in between, and makes the change from another thread, as an application thread would.
    """
    guard = _guard()
    holder: dict[str, AgentRun[None, str]] = {}
    queued: list[bool] = []
    model = Model([[_call('work', 'c1')]])
    function_model = FunctionModel(model)

    def select(ctx: ModelSelectionContext[None]) -> FunctionModel:
        if ctx.run_step == 2:
            change = holder['run'].unload_capability if unload else holder['run'].load_capability
            queued.append(_in_thread(lambda: change('guard')))
        return function_model

    async with _agent(model, guard, SelectModel(select)).iter('Hello') as run:
        holder['run'] = run
        if not unload:
            assert run.load_capability('guard') is True
        node = run.next_node
        while not isinstance(node, CallToolsNode):
            assert not isinstance(node, End)
            node = await run.next(node)
        node = await run.next(node)
        assert isinstance(node, ModelRequestNode)
        # Taken as the second request is prepared, before the model selector runs.
        assert (run.load_capability('guard') if unload else run.unload_capability('guard')) is True
        async for _ in run:
            pass

    assert queued == [True]
    loaded = [record.loaded == ['guard'] for record in _records(run.all_messages())]
    assert loaded == ([True, False] if unload else [True, False, True])


@dataclass
class _UnloadAndRetry(AbstractCapability[None]):
    """Unloads `capability_id` from `after_model_request` on the first response, then rejects it for another attempt."""

    capability_id: str
    fired: list[bool] = field(default_factory=list[bool])

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if not self.fired:
            self.fired.append(True)
            ctx.unload_capability(self.capability_id)
            raise RetryModelRequest()
        return response


async def test_a_load_while_the_step_records_an_unload_before_another_attempt_is_queued() -> None:
    """A load the application makes after the step took a hook's unload for a retry, before recording it, is queued.

    The step resolves the tools to record what the unloaded capability's tools were, so a tool's `prepare` runs in
    between, and makes the load from another thread, as an application thread would.
    """

    def ops_status() -> str:
        """Report the operations status."""
        return 'All clear.'  # pragma: no cover

    ops = Capability[None](id='ops', instructions='Ops.', tools=[ops_status], defer_loading=True, model_loadable=False)
    hook = _UnloadAndRetry('ops')
    holder: dict[str, AgentRun[None, str]] = {}
    queued: list[bool] = []

    async def load_once(ctx: RunContext[None], tool_def: ToolDefinition) -> ToolDefinition:
        if hook.fired and not queued:
            queued.append(_in_thread(lambda: holder['run'].load_capability('ops')))
        return tool_def

    # The hook can only unload on a response with tool calls, and the run records the application's load before the
    # calls of the next attempt's response.
    model = Model([[_call('work', 'c1')], [_call('work', 'c2')]])
    agent = _agent(model, ops, hook)

    @agent.tool_plain(prepare=load_once)
    def status() -> str:
        """Report the status."""
        return 'Fine.'  # pragma: no cover

    async with agent.iter('Hello') as run:
        holder['run'] = run
        assert run.load_capability('ops') is True
        async for _ in run:
            pass

    assert queued == [True]
    records = _records(run.all_messages())
    assert [(record.loaded, record.unloaded) for record in records] == [(['ops'], []), ([], ['ops']), (['ops'], [])]


async def test_a_host_only_capability_is_loaded_and_unloaded_by_the_application_but_not_by_the_model() -> None:
    def refund_status() -> str:
        """Look up a refund."""
        return 'Refunded.'  # pragma: no cover

    refunds = Capability[None](id='refunds', description='Refund tools.', tools=[refund_status], defer_loading=True)
    guard = _guard()
    model = Model([[ToolCallPart('load_capability', {'id': 'guard'}, tool_call_id='c1')]])
    async with _agent(model, guard, refunds).iter('Hello') as run:
        async for _ in run:
            pass

    returns = _returns(run.all_messages())
    assert "No capability found with id 'guard'" in str(returns['c1'])
    assert guard.seen == []

    model = Model()
    async with _agent(model, guard, refunds).iter(message_history=run.all_messages()) as resumed:
        assert resumed.load_capability('guard') is True
        node = resumed.next_node
        while not isinstance(node, CallToolsNode):
            assert not isinstance(node, End)
            node = await resumed.next(node)
        assert resumed.unload_capability('guard', reloadable=True) is True
        async for _ in resumed:
            pass
    assert [record.reloadable for record in _records(resumed.all_messages())] == [None, False]


async def test_a_load_on_a_clients_resumed_request_stays_one_from_the_application() -> None:
    """A load on the request a run resumes from a client's history goes on a request of its own.

    The client's request is marked as `sanitize_messages` marks one holding a load, so on it the application's load
    would read as the client's, which a run drops for a capability only application code can load.
    """
    client = sanitize_messages(
        [
            ModelRequest(parts=[UserPromptPart('Hello')]),
            ModelResponse(parts=[TextPart('Hi.')]),
            ModelRequest(parts=[UserPromptPart('Guard it.'), CapabilityLoadDeltaPart(loaded=['guard'])]),
        ]
    )
    model = Model([[_call('work', 'c1')]])
    guard = _guard()
    async with _agent(model, guard).iter(message_history=client) as run:
        assert run.load_capability('guard') is True
        async for _ in run:
            pass

    assert guard.seen == ['c1']
    messages = run.all_messages()
    assert messages[2].metadata == {'__pydantic_ai__': {'unstated_loads': True}}
    assert _records(messages[2:3]) == []
    assert _records(messages[3:4]) == [CapabilityLoadDeltaPart(loaded=['guard'])]
    assert messages[3].metadata is None

    model = Model([[_call('work', 'c2')]])
    guard = _guard()
    await _agent(model, guard).run('Again', message_history=messages)
    assert guard.seen == ['c2']


async def test_unloaded_capability_ids_reads_unloads_by_code_from_history() -> None:
    def ops_status() -> str:
        """Report the operations status."""
        return 'All clear.'  # pragma: no cover

    seen: list[dict[str, bool]] = []

    @dataclass
    class Reader(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.append(ctx.unloaded_capability_ids)

    def mode() -> Capability[None]:
        return Capability[None](id='mode', instructions='Mode.', tools=[ops_status], defer_loading=True)

    model = Model()
    history: list[ModelMessage] = []
    for change in ('load', 'unload', 'load', 'revoke'):
        async with _agent(model, mode(), _guard(), Reader()).iter('Hello', message_history=history) as run:
            if change == 'load':
                assert run.load_capability('mode') is True
            elif change == 'unload':
                assert run.unload_capability('mode') is True
                assert run.unload_capability(_guard()) is False
            else:
                assert run.unload_capability('mode', reloadable=False) is True
            async for _ in run:
                pass
        history = run.all_messages()

    async with _agent(model, mode(), _guard(), Reader()).iter('Hello', message_history=history) as run:
        async for _ in run:
            pass
    assert seen == [{}, {}, {'mode': True}, {}, {'mode': False}]


async def test_errors() -> None:
    guard = _guard()
    always_on = Capability[None](id='always', instructions='Always.')
    model = Model()
    async with _agent(model, guard, always_on).iter('Hello') as run:
        with pytest.raises(UserError, match=r"No capability with id 'nope' is registered in this run\."):
            run.load_capability('nope')
        with pytest.raises(UserError, match=r'Capability Guard\(id=None\) is not registered in this run\.'):
            run.unload_capability(Guard())
        with pytest.raises(
            UserError, match=r"Capability 'always' is not deferred, so it is always active and can't be loaded\."
        ):
            run.load_capability('always')
        with pytest.raises(
            UserError, match=r"Capability 'always' is not deferred, so it is always active and can't be unloaded\."
        ):
            run.unload_capability(always_on)
        async for _ in run:
            pass

    with pytest.raises(
        UserError, match=r'`AgentRun.load_capability\(\)` is not available because the agent run has ended.'
    ):
        run.load_capability('guard')
    with pytest.raises(
        UserError, match=r'`AgentRun.unload_capability\(\)` is not available because the agent run has ended.'
    ):
        run.unload_capability('guard')


async def test_a_member_of_a_deferred_group_is_loaded_with_the_group() -> None:

    member = Capability[None](id='member', instructions='Member.')
    group = CombinedCapability[None]([member], id='group', description='A group.', defer_loading=True)
    model = Model()
    async with _agent(model, group).iter('Hello') as run:
        with pytest.raises(
            UserError,
            match=(
                r"Capability 'member' is part of deferred capability 'group' and loads with it\. "
                r"Load 'group' instead\."
            ),
        ):
            run.load_capability('member')
        assert run.load_capability('group') is True
        async for _ in run:
            pass

    # The member is active with the group, so the request states its instructions.
    assert any('Member.' in text for text in _texts(model.seen[0]))


@dataclass
class _HookChanges(AbstractCapability[None]):
    """Queues a load or unload of `capability_id` from `after_model_request`, after the response of run step `step`."""

    capability_id: str
    unload: bool = False
    step: int = 1

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if ctx.run_step == self.step:
            if self.unload:
                ctx.unload_capability(self.capability_id)
            else:
                ctx.load_capability(self.capability_id)
        return response


async def test_an_application_load_a_hook_already_queued_guards_the_calls_of_the_response() -> None:
    """The application's load of a capability a hook queued is the application's, so it applies before the calls."""
    guard = _guard()
    model = Model([[_call('work', 'c1')]])
    async with _agent(model, guard, _HookChanges('guard')).iter('Hello') as run:
        node = run.next_node
        while not isinstance(node, CallToolsNode):
            assert not isinstance(node, End)
            node = await run.next(node)
        # Already queued, by the hook.
        assert run.load_capability('guard') is False
        async for _ in run:
            pass

    assert guard.seen == ['c1']
    assert _records(run.all_messages()) == [CapabilityLoadDeltaPart(loaded=['guard'])]
    assert _is_pause_record(run.all_messages()[2])


async def test_an_application_unload_a_hook_already_queued_takes_the_tool_away_from_the_calls_of_the_response() -> None:
    def ops_status() -> str:
        """Report the operations status."""
        return 'All clear.'  # pragma: no cover

    ops = Capability[None](id='ops', instructions='Ops.', tools=[ops_status], defer_loading=True, model_loadable=False)
    model = Model([[_call('work', 'c1')], [_call('ops_status', 'c2')]])
    async with _agent(model, ops, _HookChanges('ops', unload=True, step=2)).iter('Hello') as run:
        assert run.load_capability('ops') is True
        node = run.next_node
        # The hook queues the unload once the second response arrives.
        while not (isinstance(node, CallToolsNode) and len(model.seen) == 2):
            assert not isinstance(node, End)
            node = await run.next(node)
        # Already queued, by the hook.
        assert run.unload_capability('ops') is False
        async for _ in run:
            pass

    assert 'All clear.' not in str(_returns(run.all_messages())['c2'])
    assert _records(run.all_messages())[-1].unloaded == ['ops']
    # Recorded before the calls, as the application's own unload is.
    assert _is_pause_record(run.all_messages()[4])


async def test_an_application_revocation_of_an_unload_a_hook_already_queued_stops_the_model_reloading() -> None:
    """The application's `reloadable=False` holds for an unload a hook queued as reloadable."""
    guard = _guard(model_loadable=True)
    model = Model(
        [
            [_call('work', 'c1')],
            [_call('work', 'c2')],
            [ToolCallPart('load_capability', {'id': 'guard'}, tool_call_id='c3')],
        ]
    )
    async with _agent(model, guard, _HookChanges('guard', unload=True, step=2)).iter('Hello') as run:
        assert run.load_capability('guard') is True
        node = run.next_node
        while not (isinstance(node, CallToolsNode) and len(model.seen) == 2):
            assert not isinstance(node, End)
            node = await run.next(node)
        # Already queued, by the hook, as reloadable.
        assert run.unload_capability('guard', reloadable=False) is False
        async for _ in run:
            pass

    assert [(record.unloaded, record.reloadable) for record in _records(run.all_messages())] == [
        ([], None),
        (['guard'], False),
    ]
    # So the model's load of it is refused.
    assert "Capability 'guard' was unloaded and is no longer available" in str(_returns(run.all_messages())['c3'])


async def test_an_application_unload_a_hook_already_queued_stays_reloadable_with_reloadable() -> None:
    """With `reloadable=True`, the application takes over the hook's unload and leaves it reloadable."""
    guard = _guard(model_loadable=True)
    model = Model([[_call('work', 'c1')], [_call('work', 'c2')]])
    async with _agent(model, guard, _HookChanges('guard', unload=True, step=2)).iter('Hello') as run:
        assert run.load_capability('guard') is True
        node = run.next_node
        while not (isinstance(node, CallToolsNode) and len(model.seen) == 2):
            assert not isinstance(node, End)
            node = await run.next(node)
        # Already queued, by the hook, as reloadable.
        assert run.unload_capability('guard', reloadable=True) is False
        async for _ in run:
            pass

    messages = run.all_messages()
    assert [(record.unloaded, record.reloadable) for record in _records(messages)] == [([], None), (['guard'], True)]
    # Recorded before the calls, as the application's own unload is.
    assert _is_pause_record(messages[4])


async def test_runs_without_application_changes_send_the_requests_of_a_run_without_the_capability() -> None:
    """A deferred capability the application never loads changes no request, also around a paused call it resumes."""

    async def requests(*capabilities: AbstractCapability[None]) -> list[JsonValue]:
        sent: list[SentRequest] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent.append(SentRequest.of(messages, info))
            if len(sent) == 1:
                return ModelResponse(parts=[_call('work', 'c1'), _call('delete', 'c2')])
            return ModelResponse(parts=[TextPart('Done.')])

        agent = Agent[None, str | DeferredToolRequests](
            FunctionModel(respond, model_name=MODEL_NAME),
            deps_type=type(None),
            output_type=[str, DeferredToolRequests],
            capabilities=list(capabilities),
        )

        @agent.tool_plain
        def work() -> str:
            """Do some work."""
            return 'Worked.'

        @agent.tool_plain(requires_approval=True)
        def delete() -> str:
            """Delete everything."""
            return 'Deleted.'

        paused = await agent.run('Hello')
        assert isinstance(paused.output, DeferredToolRequests)
        result = await agent.run(
            message_history=paused.all_messages(), deferred_tool_results=DeferredToolResults(approvals={'c2': True})
        )
        assert result.output == 'Done.'
        assert _records(result.all_messages()) == []
        # The responses' timing differs on every run, and the model isn't sent it.
        return [
            replace(
                request,
                messages=[
                    replace(message, request_timestamp=None, duration=None)
                    if isinstance(message, ModelResponse)
                    else message
                    for message in request.messages
                ],
            ).comparable()
            for request in sent
        ]

    guard = _guard()
    with_guard = await requests(guard)
    assert len(with_guard) == 2
    assert with_guard == await requests()
    assert guard.seen == []


def _restart_agent(guards: list[Guard]) -> Callable[[FunctionModel], Agent[None, str]]:
    def make_agent(model: FunctionModel) -> Agent[None, str]:
        guard = _guard()
        guards.append(guard)
        agent = Agent(model, deps_type=type(None), capabilities=[guard])

        @agent.tool_plain
        def work() -> str:
            """Do some work."""
            return 'Worked.'

        return agent

    return make_agent


async def test_a_restart_from_after_the_record_before_the_calls_reproduces_the_run() -> None:
    """A run that stops right after recording a load ahead of the calls runs them again under the guard on a restart."""
    guards: list[Guard] = []
    make_agent = _restart_agent(guards)
    holder: dict[str, AgentRun[None, str]] = {}
    sent: list[SentRequest] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(SentRequest.of(messages, info))
        if len(sent) == 1:
            _in_thread(lambda: holder['run'].load_capability('guard'))
            return ModelResponse(parts=[_call('work', 'c1')])
        return ModelResponse(parts=[TextPart('Done.')])

    agent = make_agent(FunctionModel(respond, model_name=MODEL_NAME))
    async with agent.iter('Hello') as run:
        holder['run'] = run
        async for _ in run:
            pass
    history = run.all_messages()
    assert _is_pause_record(history[2])

    # After the record (a crash before the calls ran), after the calls' results, and after the first request.
    cuts = [
        (Cut(name='after the record before the calls', history=history[:3]), 1),
        (Cut(name='after the results of the calls', history=history[:4]), 1),
        (Cut(name='after the first request', history=history[:1]), 0),
    ]
    for cut, index in cuts:
        guards.clear()
        restarted = await restart_at(cut, make_agent)
        assert restarted.request.comparable() == sent[index].comparable(), cut.name
    # The restart from right after the record ran the call again, under the guard.
    guards.clear()
    await restart_at(cuts[0][0], make_agent)
    assert guards[0].seen == ['c1']


async def test_a_load_from_before_run_for_resumed_calls_reproduces_on_every_restart() -> None:
    """A `before_run` load recorded ahead of approved calls is read back from history on every restart."""

    @dataclass
    class LoadsWhenDeleting(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            if any(
                isinstance(part, ToolCallPart) and part.tool_name == 'delete'
                for message in ctx.messages
                for part in message.parts
            ):
                ctx.load_capability('guard')

    def make_agent(model: FunctionModel) -> Agent[None, str | DeferredToolRequests]:
        agent = Agent[None, str | DeferredToolRequests](
            model,
            deps_type=type(None),
            output_type=[str, DeferredToolRequests],
            capabilities=[_guard(), LoadsWhenDeleting()],
        )

        @agent.tool_plain(requires_approval=True)
        def delete() -> str:
            """Delete everything."""
            return 'Deleted.'

        return agent

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len([message for message in messages if isinstance(message, ModelResponse)]) == 0:
            return ModelResponse(parts=[_call('delete', 'c1')])
        return ModelResponse(parts=[TextPart('Done.')])

    reference = await assert_restart_reproduces_every_request(
        make_agent, respond, ['Delete it', Turn(deferred_tool_results=DeferredToolResults(approvals={'c1': True}))]
    )
    assert _records(reference.history) == [CapabilityLoadDeltaPart(loaded=['guard'])]


_application_thread = threading.local()
"""Marks a thread as the application's, outside the engine's durable context."""


class _ThreadAwareJournal(JournalDurability):
    """A journaling engine whose durable context excludes the application's threads, as a Temporal workflow's does.

    `workflow.in_workflow()` is `False` on a thread the application starts. With `durable=False`, the agent's
    durability is used outside a durable container, where it's transparent.
    """

    def __init__(self, *, durable: bool = True) -> None:
        super().__init__({})
        # The name a durability gives its agent's durable units; the agents here have none of their own.
        self.name = 'host_activation'
        self._durable = durable

    @property
    def in_durable_context(self) -> bool:
        return self._durable and not getattr(_application_thread, 'marked', False)


def _refusal(action: Callable[[], bool]) -> str | None:
    """The message of the `UserError` `action` raises, or `None` if it returned."""
    try:
        action()
    except UserError as error:
        return str(error)
    return None


def _refusal_from_application_thread(action: Callable[[], bool]) -> str | None:
    def marked() -> str | None:
        _application_thread.marked = True
        return _refusal(action)

    return _in_thread(marked)


@pytest.mark.parametrize('method', ['load_capability', 'unload_capability'])
async def test_a_durable_run_refuses_an_application_change_between_steps(method: str) -> None:
    """The engine doesn't record the call, so a recovered run would replay without the change: it's refused."""
    model = Model([[_call('work', 'c1')]])
    async with _agent(model, _guard(), _ThreadAwareJournal()).iter('Hello') as run:
        change = getattr(run, method)
        node = run.next_node
        while not isinstance(node, CallToolsNode):
            assert not isinstance(node, End)
            node = await run.next(node)
        refusal = _refusal(lambda: change('guard'))
        assert refusal is not None and 'durable run' in refusal and 'capability hook' in refusal
        async for _ in run:
            pass

    assert _records(run.all_messages()) == []
    assert [_states_rules(messages) for messages in model.seen] == [False, False]


@pytest.mark.parametrize('method', ['load_capability', 'unload_capability'])
async def test_a_durable_run_refuses_an_application_change_from_another_thread(method: str) -> None:
    """A call from the application's thread while a step runs is outside the engine's context, and still refused."""
    holder: dict[str, AgentRun[None, str]] = {}
    refusals: list[str | None] = []

    def change_once(index: int) -> None:
        if index == 0:
            change = getattr(holder['run'], method)
            refusals.append(_refusal_from_application_thread(lambda: change('guard')))

    model = Model([[_call('work', 'c1')]], on_request=change_once)
    async with _agent(model, _guard(), _ThreadAwareJournal()).iter('Hello') as run:
        holder['run'] = run
        async for _ in run:
            pass

    assert len(refusals) == 1 and refusals[0] is not None and 'durable run' in refusals[0]
    assert _records(run.all_messages()) == []
    assert _returns(run.all_messages()) == {'c1': 'Worked.'}


@pytest.mark.parametrize('method', ['load_capability', 'unload_capability'])
async def test_a_deprecated_wrapper_run_in_its_container_refuses_an_application_change(method: str) -> None:
    """A deprecated wrapper agent puts no durability on the run, only the capability it adds inside its container.

    `TemporalAgent`, `DBOSAgent` and `PrefectAgent` add a `RejectWorkspaceInContainer` with their engine's spec to a
    run inside their workflow or flow, which is what marks the run durable here.
    """
    in_container = RejectWorkspaceInContainer[None](spec=JournalDurability.engine_spec, capability='JournalDurability')
    model = Model([[_call('work', 'c1')]])
    async with _agent(model, _guard()).iter('Hello', capabilities=[in_container]) as run:
        change = getattr(run, method)
        refusals = [_refusal(lambda: change('guard')), _refusal_from_application_thread(lambda: change('guard'))]
        async for _ in run:
            pass

    assert all(refusal is not None and 'durable run' in refusal for refusal in refusals)
    assert _records(run.all_messages()) == []


async def test_a_run_with_durability_outside_a_durable_container_loads_from_the_application() -> None:
    """Outside its engine's container, the durability is transparent, and so is the application's load."""
    model = Model([[_call('work', 'c1')]])
    async with _agent(model, _guard(), _ThreadAwareJournal(durable=False)).iter('Hello') as run:
        assert run.load_capability('guard') is True
        async for _ in run:
            pass

    assert _records(run.all_messages()) == [CapabilityLoadDeltaPart(loaded=['guard'])]
    assert all(_states_rules(messages) for messages in model.seen)

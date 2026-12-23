"""Conformance data for Pydantic AI capabilities: tool calls that run each capability's tools offline, and scenarios.

A suite that runs every capability under some machinery, such as
[`DurableEngineSuite`][pydantic_ai.durable_exec.conformance.DurableEngineSuite] under a durable engine, reads its
cases from here: `CALLS` holds, by capability class name, the tool calls a scripted model makes and what they run
against, and `SCENARIO_RUNS` holds runs that check more than one call per response.
[`pydantic_ai_harness.conformance.CALLS`][pydantic_ai_harness.conformance.CALLS]
holds the same for the Pydantic AI Harness capabilities.

`Calls`, `CapabilityBuilder`, `ScenarioRun` and `ToolCall` are stable in 2.x, and so are the case and scenario
names: renaming one is a breaking change. Minor releases can add cases and scenarios. The stand-ins a
`build` uses are internal: what they are and their names can change.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from typing import Any, Protocol

from ..exceptions import ModelAPIError
from ..messages import (
    CapabilityEvent,
    CustomEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from ..models import Model, ModelRequestContext, ModelRequestParameters, StreamedResponse
from ..models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from ..models.wrapper import WrapperModel
from ..profiles import ModelProfile
from ..settings import ModelSettings
from ..tools import DeferredToolRequests, DeferredToolResults, RunContext
from ..toolsets import AbstractToolset, FunctionToolset
from . import (
    MCP,
    AbstractCapability,
    HandleDeferredToolCalls,
    IncludeToolReturnSchemas,
    Instrumentation,
    ModelFallback,
    PrefixTools,
    ResolveModelId,
    SetToolMetadata,
    Toolset,
    durable_operation,
)

__all__ = ('CALLS', 'SCENARIO_RUNS', 'CapabilityBuilder', 'Calls', 'ScenarioRun', 'ToolCall')

ToolCall = tuple[str, dict[str, Any]]
"""A tool call a scripted model makes: the tool's name and its arguments."""


class CapabilityBuilder(Protocol):
    """Builds what a case's calls run against.

    That's the capability, any it needs, such as a workspace, and any toolset the agent has directly, as a function
    tool the user wrote is.
    """

    def __call__(self, directory: Path, /) -> Sequence[AbstractCapability[None] | AbstractToolset[None]]:
        """The capabilities and toolsets the calls run against, built offline in `directory`.

        `directory` is a new, empty directory the build may write files to, such as the files a tool reads, and
        point a workspace at. The build needs nothing else: no network, no credentials, and no state of the test
        that runs it. A toolset it builds has an `id`, which a durable engine names its units after.
        """
        ...


@dataclass(frozen=True)
class Calls:
    """Tool calls that run a capability's tools offline, made one per model response, in order.

    The scripted model that makes them answers once it has made the last, and answers every request past them.
    """

    made: tuple[ToolCall, ...]
    """The tool calls the scripted model makes, one per response, before it answers."""
    _: KW_ONLY
    build: CapabilityBuilder
    """What the calls run against, offline: the capability, with stand-ins for any client its tools send requests
    through."""
    follow_ups: int = 0
    """How many model requests the calls cause beyond one per call: the results that arrive as follow-up messages,
    such as a backgrounded call's result, which `BackgroundTools` delivers in a later request.

    It's a total for all the calls. `DurableEngineSuite` counts it: a run makes one model request per call, one per
    follow-up and one to answer. The count is part of this stable contract.
    """
    model_profile: ModelProfile | None = None
    """The profile of the suite's model, for a capability that reads it, such as the image types a model accepts."""


@dataclass(frozen=True)
class ScenarioRun:
    """A run that checks more than one call per response: its calls, and what a correct run observes."""

    calls: Calls
    """The calls the scenario's scripted model makes, and what they run against."""
    _: KW_ONLY
    observed: tuple[str, ...]
    """What a correct run observes, each once, in order: `event:<text>` per custom or capability event,
    `enqueued:<text>` per enqueued message's event, and `message:<text>` per enqueued message in the history."""


def _echo_toolset(*, requires_approval: bool = False) -> FunctionToolset[None]:
    """A toolset with one `echo` tool, with the `id` a durable engine names its units after."""

    def echo(text: str) -> str:
        """Return `text`."""
        return text

    return FunctionToolset([echo], id='echo', requires_approval=requires_approval)


_ECHO: tuple[ToolCall, ...] = (('echo', {'text': 'echoed back unchanged'}),)
"""A call to the `echo` tool `_with_echo` adds.

Its text is long enough to be found on the wire only where it was sent: a short one such as `'hi'` also matches inside
words of the system prompt."""


def _with_echo(build: Callable[[], AbstractCapability[None]]) -> CapabilityBuilder:
    """The capability beside a toolset with one `echo` tool, for a capability whose hooks run around other tools."""
    return lambda _: [build(), Toolset(_echo_toolset())]


def _approve_all(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
    """A deferred tool call handler that approves every call."""
    return requests.build_results(approve_all=True)


def _approve_echo(_: Path) -> list[AbstractCapability[None]]:
    """An approving `HandleDeferredToolCalls` beside an `echo` tool that needs approval, so the handler answers it."""
    return [HandleDeferredToolCalls(_approve_all), Toolset(_echo_toolset(requires_approval=True))]


def _mcp(_: Path) -> list[AbstractCapability[None]]:
    """`MCP` with an in-process server, which has instructions and one tool. Needs `fastmcp`'s server."""
    from fastmcp.server import FastMCP

    from ..mcp import MCPToolset

    server: FastMCP[None] = FastMCP('extra', instructions='Extra server instructions.')

    @server.tool()
    def extra_tool() -> str:
        return 'extra'

    return [MCP(local=MCPToolset(server, id='extra'))]


_FALLBACK_MODEL_ID = 'conformance:fallback'
"""The model ID `_model_fallback` falls back to, which its `ResolveModelId` builds into `_fallback_model()`."""


class _UnavailableStepModel(WrapperModel):
    """The step model, unavailable for the run's first request, as a provider's API error would make it.

    The fallback model is never unavailable.
    """

    def _check_available(self, messages: list[ModelMessage]) -> None:
        if self.wrapped.model_name != _FALLBACK_MODEL_ID and not any(
            isinstance(message, ModelResponse) for message in messages
        ):
            raise ModelAPIError(self.model_name, 'the step model is unavailable')

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self._check_available(messages)
        return await super().request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        self._check_available(messages)
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as response:
            yield response


@dataclass
class _UnavailableFirst(AbstractCapability[None]):
    """Makes the step model unavailable for the run's first request, so `ModelFallback` moves on from it."""

    def get_wrapper_model(self, model: Model) -> Model | None:
        return _UnavailableStepModel(model)


def _fallback_model() -> Model:
    """A model that makes the `echo` call, under whatever name the agent gives the tool, with the scripted ID.

    Below `'operator'`, the one tool it's offered is the gate tool of the capability that holds `echo`, so it makes the
    call through that.
    """

    def call(info: AgentInfo) -> ToolCallPart:
        [echo] = info.function_tools
        (name, args), *_ = _ECHO
        if echo.name != name and 'tool_name' in echo.parameters_json_schema.get('properties', {}):
            args = {'tool_name': name, 'args_json': json.dumps(args)}
        return ToolCallPart(echo.name, args, tool_call_id='call_0')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[call(info)])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        part = call(info)
        yield {0: DeltaToolCall(part.tool_name, part.args_as_json_str(), tool_call_id=part.tool_call_id)}

    return FunctionModel(respond, stream_function=stream, model_name=_FALLBACK_MODEL_ID)


def _model_fallback(_: Path) -> list[AbstractCapability[None]]:
    """`ModelFallback` from a step model that's unavailable for the first request, so a stand-in makes the call.

    The fallback is a model ID that `ResolveModelId` builds, rather than an instance, which a durable engine would
    need registered, so any engine builds it where the request runs. The step model answers the next step itself,
    as a step starts at the model selected for it again.
    """
    return [
        ModelFallback[None](_FALLBACK_MODEL_ID),
        _UnavailableFirst(),
        ResolveModelId[None](lambda ctx, model_id: _fallback_model() if model_id == _FALLBACK_MODEL_ID else None),
        Toolset(_echo_toolset()),
    ]


CALLS: Mapping[str, Calls] = {
    'HandleDeferredToolCalls': Calls((('echo', {'text': 'echoed once approved'}),), build=_approve_echo),
    'IncludeToolReturnSchemas': Calls(_ECHO, build=_with_echo(IncludeToolReturnSchemas)),
    'Instrumentation': Calls(_ECHO, build=_with_echo(Instrumentation)),
    'MCP': Calls((('extra_tool', {}),), build=_mcp),
    'ModelFallback': Calls(_ECHO, build=_model_fallback),
    'PrefixTools': Calls(
        (('extra_echo', {'text': 'hi'}),), build=lambda _: [PrefixTools(Toolset(_echo_toolset()), prefix='extra')]
    ),
    'SetToolMetadata': Calls(_ECHO, build=_with_echo(lambda: SetToolMetadata(source='case'))),
    'Toolset': Calls(_ECHO, build=lambda _: [Toolset(_echo_toolset())]),
}
"""The calls that run each core capability's tools offline, keyed by capability class name."""


@dataclass(kw_only=True)
class _ScenarioNote(CustomEvent, name='pydantic_ai_conformance_scenario_note'):
    """What a scenario's function tool emits: an application event."""

    text: str


@dataclass(kw_only=True)
class _ScenarioCapabilityNote(CapabilityEvent, namespace='pydantic_ai_conformance', name='scenario_capability_note'):
    """What a scenario's capability emits, from a hook or a durable unit."""

    text: str


def _scenario_tool(*, emit: bool = False, enqueue: bool = False) -> FunctionToolset[None]:
    """A toolset with one `work` tool, which emits or enqueues from where a function tool runs."""
    toolset = FunctionToolset[None](id='scenario')

    @toolset.tool
    async def work(ctx: RunContext[None]) -> str:
        if emit:
            await ctx.emit(_ScenarioNote(text='tool'))
        if enqueue:
            ctx.enqueue('note from the tool')
        return 'worked'

    return toolset


def _after_the_tool(ctx: RunContext[None]) -> bool:
    """Whether the request about to be made is the one after `work` returned: true once per run, deterministically."""
    last = ctx.messages[-1] if ctx.messages else None
    return isinstance(last, ModelRequest) and any(
        isinstance(part, ToolReturnPart) and part.tool_name == 'work' for part in last.parts
    )


@dataclass
class _InUnit(AbstractCapability[None]):
    """Emits or enqueues inside a `@durable_operation`, before the request after `work`."""

    emit: bool = False
    enqueue: bool = False
    id: str | None = 'in_unit'

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if _after_the_tool(ctx):
            await self.act(ctx)
        return request_context

    @durable_operation('act')
    async def act(self, ctx: RunContext[None]) -> None:
        if self.emit:
            await ctx.emit(_ScenarioCapabilityNote(text='unit'))
        if self.enqueue:
            ctx.enqueue('note from the unit')


@dataclass
class _FromHook(AbstractCapability[None]):
    """Emits and enqueues from a hook, in workflow code, before the request after `work`."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if _after_the_tool(ctx):
            await ctx.emit(_ScenarioCapabilityNote(text='hook'))
            ctx.enqueue('note from the hook')
        return request_context


def _scenario(
    build: Callable[[], Sequence[AbstractCapability[None] | AbstractToolset[None]]], *observed: str
) -> ScenarioRun:
    """A scenario whose model makes one `work` call, a function tool of the agent's own, then answers."""
    return ScenarioRun(Calls((('work', {}),), build=lambda _: build()), observed=observed)


SCENARIO_RUNS: Mapping[str, ScenarioRun] = {
    'RunContext.emit_from_tool': _scenario(lambda: [_scenario_tool(emit=True)], 'event:tool'),
    'RunContext.enqueue_from_tool': _scenario(
        lambda: [_scenario_tool(enqueue=True)], 'enqueued:note from the tool', 'message:note from the tool'
    ),
    'RunContext.emit_in_unit': _scenario(lambda: [_scenario_tool(), _InUnit(emit=True)], 'event:unit'),
    'RunContext.enqueue_in_unit': _scenario(
        lambda: [_scenario_tool(), _InUnit(enqueue=True)], 'enqueued:note from the unit', 'message:note from the unit'
    ),
    'RunContext.emit_enqueue_from_hook': _scenario(
        lambda: [_scenario_tool(), _FromHook()],
        'event:hook',
        'enqueued:note from the hook',
        'message:note from the hook',
    ),
}
"""Runs that check more than one call per response, keyed `<owner>.<scenario>`.

The `RunContext` ones call [`ctx.emit`][pydantic_ai.tools.RunContext.emit] and
[`ctx.enqueue`][pydantic_ai.tools.RunContext.enqueue] from a function tool, from inside a durable unit (a
[`@durable_operation`][pydantic_ai.capabilities.durable_operation]), and from a hook.
"""

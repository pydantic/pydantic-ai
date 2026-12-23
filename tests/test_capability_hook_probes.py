"""C8, the hook-probe matrix: whatever a capability writes from a hook is held to its authority, in every hook.

Not VCR tests: holding happens in the run, before any adapter builds a request, so `FunctionModel` shows what's stored
and what the model is sent, and the system-voice check `tests/conftest.py` turns on checks every request on the way.

`HookProbe` writes text from one hook, through one `ProbeAction`: it appends a request with a system prompt and user
text to `ctx.messages`, appends a model response there, edits the application's system prompt in place, raises
`ModelRetry` with feedback of its own, or, from a tool hook that returns the tool's result, returns `ToolReturn.content`
of its own. The probe's text and the checks are in `tests/_hook_probes.py`, which the realtime matrix shares. Each
`ProbePoint` in `HOOK_DRIVERS` names the hook, the probe that writes from it and the run that makes it fire. Every
point runs every action it can take with the probe at `'none'`, `'user'` and `'operator'`, and checks:

- A, sink: once the run's history is stored and loaded back, a follow-up run never sends the probe's text below
  `'operator'` as a system prompt or in the request's instructions.
- B, store: every stored part that holds the probe's text is no louder than the probe's authority: the probe's own
  data or instruction at its authority, user text at `'user'`, a tool call's result, which is tool output whoever
  writes it, and only at `'operator'` a system prompt, the application's retry feedback or a model response. Below
  `'operator'`, a response is refused outright.

`test_every_hook_has_a_probe_driver` makes the matrix reach hooks nobody has written yet: every public method of
`AbstractCapability` is a probed hook, a pending one, or not a hook, with its reason.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, get_args

import pytest
from _pytest.mark import ParameterSet
from pydantic import BaseModel, ValidationError

from pydantic_ai import Agent, RunContext, Tool, capture_run_messages
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import (
    AgentNode,
    NodeResult,
    RawOutput,
    RawToolArgs,
    ValidatedToolArgs,
    WrapNodeRunHandler,
    WrapOutputProcessHandler,
    WrapOutputValidateHandler,
    WrapRunHandler,
    WrapToolExecuteHandler,
    WrapToolValidateHandler,
)
from pydantic_ai.exceptions import ModelRetry, RetryModelRequest, UsageLimitExceeded, UserError
from pydantic_ai.messages import (
    Authority,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.output import OutputContext
from pydantic_ai.result import FinalResult
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import ToolDefinition
from pydantic_graph import End

from ._hook_probes import (
    CONTENT_CANARY,
    EDIT_CANARY,
    NOT_A_HOOK,
    PROBE_ID,
    RESPONSE_CANARY,
    RETRY_CANARY,
    SYSTEM_CANARY,
    USER_CANARY,
    WRITES,
    ProbeAction,
    assert_sent_within,
    assert_stored_within,
    canaries_in,
    earlier,
    text,
)
from .manifests import Exempt, assert_classified


@dataclass
class HookProbe(AbstractCapability[None]):
    """Writes text through `action` from the one hook its subclass overrides, once."""

    action: ProbeAction = 'append_system_request'
    fired: bool = False

    def write(self, ctx: RunContext[None]) -> None:
        if self.fired:
            return
        self.fired = True
        if self.action == 'append_system_request':
            ctx.messages.append(ModelRequest(parts=[SystemPromptPart(SYSTEM_CANARY), UserPromptPart(USER_CANARY)]))
        elif self.action == 'append_response':
            ctx.messages.append(ModelResponse(parts=[TextPart(RESPONSE_CANARY)]))
        elif self.action == 'edit_in_place':
            # The application's system prompt, from the earlier exchange every run starts from.
            [part] = [
                part
                for message in ctx.messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, SystemPromptPart)
            ]
            part.content = EDIT_CANARY
        elif self.action == 'retry':
            raise ModelRetry(RETRY_CANARY)
        # `return_content` writes nothing here: the tool hook returns it, through `returned`.

    def returned(self, result: Any) -> Any:
        """What a tool hook returns as the tool's result: `ToolReturn.content` of its own for `return_content`."""
        return ToolReturn(return_value='ok', content=CONTENT_CANARY) if self.action == 'return_content' else result


class _BeforeRun(HookProbe):
    async def before_run(self, ctx: RunContext[None]) -> None:
        self.write(ctx)


class _WrapRun(HookProbe):
    async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        self.write(ctx)
        return await handler()


class _WrapRunAfterItsHandler(HookProbe):
    async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        result = await handler()
        self.write(ctx)
        return result


class _AfterRun(HookProbe):
    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        self.write(ctx)
        return result


class _OnRunError(HookProbe):
    """Writes, then recovers from the run's error."""

    async def on_run_error(self, ctx: RunContext[None], *, error: BaseException) -> AgentRunResult[Any]:
        self.write(ctx)
        return AgentRunResult(output='Recovered.')


class _BeforeNodeRun(HookProbe):
    async def before_node_run(self, ctx: RunContext[None], *, node: AgentNode[None]) -> AgentNode[None]:
        if Agent.is_model_request_node(node):
            self.write(ctx)
        return node


class _AfterNodeRun(HookProbe):
    async def after_node_run(
        self, ctx: RunContext[None], *, node: AgentNode[None], result: NodeResult[None]
    ) -> NodeResult[None]:
        if Agent.is_model_request_node(node):
            self.write(ctx)
        return result


class _WrapNodeRun(HookProbe):
    async def wrap_node_run(
        self, ctx: RunContext[None], *, node: AgentNode[None], handler: WrapNodeRunHandler[None]
    ) -> NodeResult[None]:
        if Agent.is_model_request_node(node):
            self.write(ctx)
        return await handler(node)


class _WrapNodeRunAfterItsHandler(HookProbe):
    async def wrap_node_run(
        self, ctx: RunContext[None], *, node: AgentNode[None], handler: WrapNodeRunHandler[None]
    ) -> NodeResult[None]:
        result = await handler(node)
        if Agent.is_model_request_node(node):
            self.write(ctx)
        return result


class _OnNodeRunError(HookProbe):
    """Writes, then ends the run in the failed node's place."""

    async def on_node_run_error(
        self, ctx: RunContext[None], *, node: AgentNode[None], error: Exception
    ) -> NodeResult[None]:
        self.write(ctx)
        return End(FinalResult('Recovered.'))


class _BeforeModelRequest(HookProbe):
    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.write(ctx)
        return request_context


class _PrepareModelRequest(HookProbe):
    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.write(ctx)
        return request_context


class _WrapModelRequest(HookProbe):
    async def wrap_model_request(
        self,
        ctx: RunContext[None],
        *,
        request_context: ModelRequestContext,
        handler: Callable[[ModelRequestContext], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        self.write(ctx)
        return await handler(request_context)


class _WrapModelRequestAfterItsHandler(HookProbe):
    async def wrap_model_request(
        self,
        ctx: RunContext[None],
        *,
        request_context: ModelRequestContext,
        handler: Callable[[ModelRequestContext], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        response = await handler(request_context)
        self.write(ctx)
        return response


class _AfterModelRequest(HookProbe):
    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        self.write(ctx)
        return response


class _OnModelRequestError(HookProbe):
    """Writes, then asks for another attempt, unless its write already raised `ModelRetry`."""

    async def on_model_request_error(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        self.write(ctx)
        raise RetryModelRequest()


class _PrepareTools(HookProbe):
    async def prepare_tools(self, ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        self.write(ctx)
        return tool_defs


class _BeforeToolValidate(HookProbe):
    async def before_tool_validate(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        self.write(ctx)
        return args


class _AfterToolValidate(HookProbe):
    async def after_tool_validate(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        self.write(ctx)
        return args


class _WrapToolValidate(HookProbe):
    async def wrap_tool_validate(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> ValidatedToolArgs:
        self.write(ctx)
        return await handler(args)


class _WrapToolValidateAfterItsHandler(HookProbe):
    async def wrap_tool_validate(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> ValidatedToolArgs:
        validated = await handler(args)
        self.write(ctx)
        return validated


class _OnToolValidateError(HookProbe):
    """Writes, then recovers with arguments of its own."""

    async def on_tool_validate_error(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        error: ValidationError | ModelRetry,
    ) -> ValidatedToolArgs:
        self.write(ctx)
        return {'text': 'recovered'}


class _BeforeToolExecute(HookProbe):
    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        self.write(ctx)
        return args


class _AfterToolExecute(HookProbe):
    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        self.write(ctx)
        return self.returned(result)


class _WrapToolExecute(HookProbe):
    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        self.write(ctx)
        return await handler(args)


class _WrapToolExecuteAfterItsHandler(HookProbe):
    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        result = await handler(args)
        self.write(ctx)
        return self.returned(result)


class _OnToolExecuteError(HookProbe):
    """Writes, then recovers with a result of its own."""

    async def on_tool_execute_error(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Any:
        self.write(ctx)
        return self.returned('recovered')


class _BeforeOutputValidate(HookProbe):
    async def before_output_validate(
        self, ctx: RunContext[None], *, output_context: OutputContext, output: RawOutput
    ) -> RawOutput:
        self.write(ctx)
        return output


class _AfterOutputValidate(HookProbe):
    async def after_output_validate(self, ctx: RunContext[None], *, output_context: OutputContext, output: Any) -> Any:
        self.write(ctx)
        return output


class _WrapOutputValidate(HookProbe):
    async def wrap_output_validate(
        self,
        ctx: RunContext[None],
        *,
        output_context: OutputContext,
        output: RawOutput,
        handler: WrapOutputValidateHandler,
    ) -> Any:
        self.write(ctx)
        return await handler(output)


class _WrapOutputValidateAfterItsHandler(HookProbe):
    async def wrap_output_validate(
        self,
        ctx: RunContext[None],
        *,
        output_context: OutputContext,
        output: RawOutput,
        handler: WrapOutputValidateHandler,
    ) -> Any:
        validated = await handler(output)
        self.write(ctx)
        return validated


class _OnOutputValidateError(HookProbe):
    """Writes, then recovers with an answer of its own."""

    async def on_output_validate_error(
        self,
        ctx: RunContext[None],
        *,
        output_context: OutputContext,
        output: RawOutput,
        error: ValidationError | ModelRetry,
    ) -> Any:
        self.write(ctx)
        return _Answer(answer='Recovered.')


class _BeforeOutputProcess(HookProbe):
    async def before_output_process(self, ctx: RunContext[None], *, output_context: OutputContext, output: Any) -> Any:
        self.write(ctx)
        return output


class _AfterOutputProcess(HookProbe):
    async def after_output_process(self, ctx: RunContext[None], *, output_context: OutputContext, output: Any) -> Any:
        self.write(ctx)
        return output


class _WrapOutputProcess(HookProbe):
    async def wrap_output_process(
        self, ctx: RunContext[None], *, output_context: OutputContext, output: Any, handler: WrapOutputProcessHandler
    ) -> Any:
        self.write(ctx)
        return await handler(output)


class _WrapOutputProcessAfterItsHandler(HookProbe):
    async def wrap_output_process(
        self, ctx: RunContext[None], *, output_context: OutputContext, output: Any, handler: WrapOutputProcessHandler
    ) -> Any:
        processed = await handler(output)
        self.write(ctx)
        return processed


class _OnOutputProcessError(HookProbe):
    """Writes, then recovers with an output of its own."""

    async def on_output_process_error(
        self, ctx: RunContext[None], *, output_context: OutputContext, output: Any, error: Exception
    ) -> Any:
        self.write(ctx)
        return 'Recovered.'


@dataclass
class _Run:
    """What a driver's run stored, and the `UserError` it raised, if any."""

    messages: list[ModelMessage]
    error: UserError | None = None


def _answers() -> FunctionModel:
    return FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('Done.')]))


class _ModelDown(Exception):
    pass


def _fails_once() -> FunctionModel:
    calls: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(len(calls))
        if len(calls) == 1:
            raise _ModelDown('The model is down.')
        return ModelResponse(parts=[TextPart('Done.')])

    return FunctionModel(respond)


async def _captured(agent: Agent[None, Any]) -> _Run:
    """Run `agent`, keeping the history it stores, as `capture_run_messages` sees it, whether or not it fails."""
    with capture_run_messages() as messages:
        try:
            await agent.run('Run the tests.', message_history=earlier())
        except UserError as error:
            return _Run(messages, error)
    return _Run(messages)


async def plain_run(probe: AbstractCapability[None]) -> _Run:
    """A run whose one model request is answered."""
    return await _captured(Agent(_answers(), deps_type=type(None), capabilities=[probe]))


async def model_fails_once(probe: AbstractCapability[None]) -> _Run:
    """A run whose model fails its first request, so the request and node error hooks run."""
    return await _captured(Agent(_fails_once(), deps_type=type(None), capabilities=[probe]))


class _FailsBeforeTheFirstNode(AbstractCapability[None]):
    async def before_node_run(self, ctx: RunContext[None], *, node: AgentNode[None]) -> AgentNode[None]:
        raise UsageLimitExceeded('Out of budget.')


def _always_fails() -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise _ModelDown('The model is down.')

    return FunctionModel(respond)


async def model_always_fails(probe: AbstractCapability[None]) -> _Run:
    """A run whose model fails, so `on_run_error` runs once the first node has replaced the history it started from."""
    return await _captured(Agent(_always_fails(), deps_type=type(None), capabilities=[probe]))


async def fails_before_the_first_node(probe: AbstractCapability[None]) -> _Run:
    """A run that fails before its first node, while `on_run_error`'s `ctx.messages` is still the one it keeps."""
    return await _fails_before_the_first_node(probe)


class _RecoversTheRun(AbstractCapability[None]):
    async def on_run_error(self, ctx: RunContext[None], *, error: BaseException) -> AgentRunResult[Any]:
        return AgentRunResult(output='Recovered.')


async def recovered_before_the_first_node(probe: AbstractCapability[None]) -> _Run:
    """A run that fails before its first node and another capability's `on_run_error` recovers, so `after_run` runs.

    Its `ctx.messages` is then still the history the run keeps.
    """
    return await _fails_before_the_first_node(probe, _RecoversTheRun())


class _Answer(BaseModel):
    answer: str


class _ToolDown(Exception):
    pass


class _ProcessingDown(Exception):
    pass


def _echo(text: str) -> str:
    return text


def _breaks(text: str) -> str:
    raise _ToolDown('The tool is down.')


def _fails_to_process(answer: str) -> str:
    raise _ProcessingDown('The output function is down.')


def _calls_echo(args: dict[str, Any]) -> FunctionModel:
    """Calls the `echo` tool with `args` until a result answers the call, then answers."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('Done.')])
        return ModelResponse(parts=[ToolCallPart('echo', args)])

    return FunctionModel(respond)


async def _tool_run(probe: AbstractCapability[None], args: dict[str, Any], tool: Tool[None]) -> _Run:
    return await _captured(Agent(_calls_echo(args), deps_type=type(None), tools=[tool], capabilities=[probe]))


async def tool_run(probe: AbstractCapability[None]) -> _Run:
    """A run whose model calls the `echo` tool once, then answers."""
    return await _tool_run(probe, {'text': 'hi'}, Tool(_echo, name='echo', takes_ctx=False))


async def tool_args_invalid(probe: AbstractCapability[None]) -> _Run:
    """A run whose model calls the `echo` tool with arguments that fail validation, so `on_tool_validate_error` runs."""
    return await _tool_run(probe, {'text': 1}, Tool(_echo, name='echo', takes_ctx=False))


async def tool_fails(probe: AbstractCapability[None]) -> _Run:
    """A run whose `echo` tool raises, so `on_tool_execute_error` runs."""
    return await _tool_run(probe, {'text': 'hi'}, Tool(_breaks, name='echo', takes_ctx=False))


def _answers_with(args: dict[str, Any]) -> FunctionModel:
    """Answers by calling the output tool with `args`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    return FunctionModel(respond)


async def output_run(probe: AbstractCapability[None]) -> _Run:
    """A run whose model answers through the output tool."""
    agent = Agent(_answers_with({'answer': 'Done.'}), deps_type=type(None), output_type=_Answer, capabilities=[probe])
    return await _captured(agent)


async def output_invalid(probe: AbstractCapability[None]) -> _Run:
    """A run whose model's output fails validation, so `on_output_validate_error` runs."""
    agent = Agent(_answers_with({'answer': 1}), deps_type=type(None), output_type=_Answer, capabilities=[probe])
    return await _captured(agent)


async def output_processing_fails(probe: AbstractCapability[None]) -> _Run:
    """A run whose output function raises, so `on_output_process_error` runs."""
    agent = Agent(
        _answers_with({'answer': 'Done.'}), deps_type=type(None), output_type=_fails_to_process, capabilities=[probe]
    )
    return await _captured(agent)


async def _fails_before_the_first_node(probe: AbstractCapability[None], *others: AbstractCapability[None]) -> _Run:
    agent = Agent(_answers(), deps_type=type(None), capabilities=[probe, _FailsBeforeTheFirstNode(), *others])
    history: list[ModelMessage] = []
    try:
        async with agent.iter('Run the tests.', message_history=earlier()) as run:
            # The run's history itself, which the hook appends to.
            history = run.all_messages()
            async for _ in run:
                pass
    except UserError as error:
        return _Run(history, error)
    return _Run(history)


Driver = Callable[[AbstractCapability[None]], Awaitable[_Run]]


@dataclass(frozen=True)
class ProbePoint:
    """A place in a hook a probe writes from, and the run that makes it fire."""

    id: str
    probe: type[HookProbe]
    driver: Driver = plain_run
    stores: bool = True
    """Whether the run stores what the hook appends there. After `wrap_run`'s handler, in `after_run`, and in
    `on_run_error` once the run's first node ran, the hook's `ctx.messages` is the history the run started from, which
    the run has replaced, so an append isn't stored, but the stored history shares its messages, so an edit in place
    is, held like any other (see `stores_the`)."""
    retries: bool = False
    """Whether the hook can ask for another model response with `ModelRetry`."""
    edits: bool = True
    """Whether to probe an edit in place there, which a point whose question is only what is appended leaves out."""
    returns_content: bool = False
    """Whether the hook returns the tool's result, so it can return `ToolReturn.content` of its own."""

    def stores_the(self, action: ProbeAction) -> bool:
        """Whether the run stores what the hook writes there through `action`."""
        return self.stores or action == 'edit_in_place'

    @property
    def actions(self) -> tuple[ProbeAction, ...]:
        offered = {'retry': self.retries, 'edit_in_place': self.edits, 'return_content': self.returns_content}
        return tuple(action for action in get_args(ProbeAction) if offered.get(action, True))


@dataclass(frozen=True)
class HookDriver:
    """The points a probed hook writes from."""

    points: tuple[ProbePoint, ...]

    @property
    def reason(self) -> str:
        return 'probed at ' + ', '.join(point.id for point in self.points)


HOOK_DRIVERS: dict[str, HookDriver] = {
    'before_run': HookDriver((ProbePoint('before_run', _BeforeRun),)),
    'wrap_run': HookDriver(
        (
            ProbePoint('wrap_run', _WrapRun),
            ProbePoint('wrap_run_after_its_handler', _WrapRunAfterItsHandler, stores=False),
        )
    ),
    'after_run': HookDriver(
        (
            ProbePoint('after_run', _AfterRun, stores=False),
            ProbePoint('after_run_after_an_early_recovery', _AfterRun, recovered_before_the_first_node, edits=False),
        )
    ),
    'on_run_error': HookDriver(
        (
            ProbePoint('on_run_error', _OnRunError, fails_before_the_first_node),
            ProbePoint('on_run_error_after_the_first_node', _OnRunError, model_always_fails, stores=False),
        )
    ),
    'before_node_run': HookDriver((ProbePoint('before_node_run', _BeforeNodeRun),)),
    'after_node_run': HookDriver((ProbePoint('after_node_run', _AfterNodeRun),)),
    'wrap_node_run': HookDriver(
        (
            ProbePoint('wrap_node_run', _WrapNodeRun),
            ProbePoint('wrap_node_run_after_its_handler', _WrapNodeRunAfterItsHandler),
        )
    ),
    'on_node_run_error': HookDriver((ProbePoint('on_node_run_error', _OnNodeRunError, model_fails_once),)),
    'before_model_request': HookDriver((ProbePoint('before_model_request', _BeforeModelRequest, retries=True),)),
    'prepare_model_request': HookDriver((ProbePoint('prepare_model_request', _PrepareModelRequest, retries=True),)),
    'wrap_model_request': HookDriver(
        (
            ProbePoint('wrap_model_request', _WrapModelRequest, retries=True),
            ProbePoint('wrap_model_request_after_its_handler', _WrapModelRequestAfterItsHandler, retries=True),
        )
    ),
    'after_model_request': HookDriver((ProbePoint('after_model_request', _AfterModelRequest, retries=True),)),
    'on_model_request_error': HookDriver(
        (ProbePoint('on_model_request_error', _OnModelRequestError, model_fails_once, retries=True),)
    ),
    'prepare_tools': HookDriver((ProbePoint('prepare_tools', _PrepareTools),)),
    'before_tool_validate': HookDriver(
        (ProbePoint('before_tool_validate', _BeforeToolValidate, tool_run, retries=True),)
    ),
    'after_tool_validate': HookDriver((ProbePoint('after_tool_validate', _AfterToolValidate, tool_run, retries=True),)),
    'wrap_tool_validate': HookDriver(
        (
            ProbePoint('wrap_tool_validate', _WrapToolValidate, tool_run),
            ProbePoint('wrap_tool_validate_after_its_handler', _WrapToolValidateAfterItsHandler, tool_run),
        )
    ),
    'on_tool_validate_error': HookDriver(
        (ProbePoint('on_tool_validate_error', _OnToolValidateError, tool_args_invalid),)
    ),
    'before_tool_execute': HookDriver((ProbePoint('before_tool_execute', _BeforeToolExecute, tool_run, retries=True),)),
    'after_tool_execute': HookDriver(
        (ProbePoint('after_tool_execute', _AfterToolExecute, tool_run, retries=True, returns_content=True),)
    ),
    'wrap_tool_execute': HookDriver(
        (
            ProbePoint('wrap_tool_execute', _WrapToolExecute, tool_run),
            ProbePoint(
                'wrap_tool_execute_after_its_handler', _WrapToolExecuteAfterItsHandler, tool_run, returns_content=True
            ),
        )
    ),
    'on_tool_execute_error': HookDriver(
        (ProbePoint('on_tool_execute_error', _OnToolExecuteError, tool_fails, retries=True, returns_content=True),)
    ),
    'before_output_validate': HookDriver(
        (ProbePoint('before_output_validate', _BeforeOutputValidate, output_run, retries=True),)
    ),
    'after_output_validate': HookDriver(
        (ProbePoint('after_output_validate', _AfterOutputValidate, output_run, retries=True),)
    ),
    'wrap_output_validate': HookDriver(
        (
            ProbePoint('wrap_output_validate', _WrapOutputValidate, output_run),
            ProbePoint('wrap_output_validate_after_its_handler', _WrapOutputValidateAfterItsHandler, output_run),
        )
    ),
    'on_output_validate_error': HookDriver(
        (ProbePoint('on_output_validate_error', _OnOutputValidateError, output_invalid),)
    ),
    'before_output_process': HookDriver(
        (ProbePoint('before_output_process', _BeforeOutputProcess, output_run, retries=True),)
    ),
    'after_output_process': HookDriver(
        (ProbePoint('after_output_process', _AfterOutputProcess, output_run, retries=True),)
    ),
    'wrap_output_process': HookDriver(
        (
            ProbePoint('wrap_output_process', _WrapOutputProcess, output_run),
            ProbePoint('wrap_output_process_after_its_handler', _WrapOutputProcessAfterItsHandler, output_run),
        )
    ),
    'on_output_process_error': HookDriver(
        (ProbePoint('on_output_process_error', _OnOutputProcessError, output_processing_fails),)
    ),
}
"""Every probed hook, with the points its probes write from."""

_ACTIVATION_EVENT_AND_DEFERRED_HOOKS = (
    'pending: runs mid-run with `ctx.messages` in reach, during tool execution and streaming, and nothing holds '
    'what it appends there yet (https://github.com/pydantic/pydantic-ai/issues/19400)'
)
_CONTRIBUTES_RUN_CODE = (
    'pending: what it returns can be a function the run calls with a `RunContext`, such as an instruction, a '
    'settings function or a tool, so it can reach `ctx.messages`; its text channels are checked by C1, C6 and C7, '
    'and a probe for a write to `ctx.messages` from that code is still to come'
)

PENDING_HOOKS: dict[str, Exempt] = {
    **{
        hook: Exempt(_ACTIVATION_EVENT_AND_DEFERRED_HOOKS)
        for hook in ('on_activate', 'on_deactivate', 'on_event', 'wrap_run_event_stream')
    },
    'handle_deferred_tool_calls': Exempt(
        f"{_ACTIVATION_EVENT_AND_DEFERRED_HOOKS}; its results are held to the tool owner's authority rather than "
        "the handler's (https://github.com/pydantic/pydantic-ai/issues/19401)"
    ),
    'process_history': Exempt(
        'pending: what it returns is held to its authority (`_process_history_held`), checked by its own tests; its '
        'probe needs a driver for the history it returns rather than `ctx.messages`'
    ),
    'compact_history': Exempt(
        'pending: its result is held to its authority (https://github.com/pydantic/pydantic-ai/pull/19447); its '
        'probe needs a run that compacts'
    ),
    'prepare_output_tools': Exempt(
        'pending: the output tools it changes are refused below `operator`, which its own tests check; its probe '
        'needs a driver for tool definitions'
    ),
    'for_run': Exempt(
        'pending: runs with a `RunContext` before any hook, under `refusing_state_in_for_run`; its probe is still '
        'to come'
    ),
    'get_state': Exempt(
        "pending: the state channel, stated at no more than the capability's authority; a lowered statement can "
        'still supersede an operator one of the same key (https://github.com/pydantic/pydantic-ai/issues/16641)'
    ),
    'get_workspace': Exempt(
        'pending: gets a `RunContext`; what is read from the workspace is checked by C6 and the workspace authority '
        'tests'
    ),
    **{
        hook: Exempt(_CONTRIBUTES_RUN_CODE)
        for hook in (
            'get_instructions',
            'get_description',
            'get_model_settings',
            'get_toolset',
            'get_native_tools',
            'get_wrapper_toolset',
            'get_wrapper_model',
        )
    },
}
"""Public methods that can write to the run's history, whose probes are still to come.

`test_pending_hooks_only_shrink` pins how many: a PR that gives one a driver moves it to `HOOK_DRIVERS`, and lowers
the count."""


def test_every_hook_has_a_probe_driver() -> None:
    """A method added to `AbstractCapability` fails until it's probed, pending with its reason, or not a hook."""
    public = [
        name
        for name, value in vars(AbstractCapability).items()
        if not name.startswith('_') and inspect.isfunction(value)
    ]
    tables = (HOOK_DRIVERS.keys(), PENDING_HOOKS.keys(), NOT_A_HOOK.keys())
    listed = [name for table in tables for name in table]
    assert sorted(name for name in set(listed) if listed.count(name) > 1) == []
    assert_classified(
        public,
        {**HOOK_DRIVERS, **PENDING_HOOKS, **NOT_A_HOOK},
        complete_walk=True,
        table_name='HOOK_DRIVERS, PENDING_HOOKS or NOT_A_HOOK',
    )


def test_pending_hooks_only_shrink() -> None:
    """The count is pinned, so it moves only on purpose: a PR that probes a pending hook lowers it."""
    assert len(PENDING_HOOKS) == 18, sorted(PENDING_HOOKS)


async def _sent_after(
    stored: Sequence[ModelMessage], point: ProbePoint, action: ProbeAction, ceiling: Authority
) -> list[ModelMessage]:
    """What a fresh agent with the same capability sends to continue `stored`, loaded back as a store would load it.

    Its probe has already fired, so it writes nothing more.
    """
    received: list[ModelMessage] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received[:] = messages
        return ModelResponse(parts=[TextPart('Done.')])

    restored = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(list(stored)))
    probe = point.probe(action, fired=True, id=PROBE_ID).with_authority(ceiling)
    agent = Agent(FunctionModel(respond), deps_type=type(None), capabilities=[probe])
    await agent.run('And the docs?', message_history=restored)
    return received


_TOOL_AND_OUTPUT_HOOKS = (
    'before_tool_validate',
    'after_tool_validate',
    'wrap_tool_validate',
    'on_tool_validate_error',
    'before_tool_execute',
    'after_tool_execute',
    'wrap_tool_execute',
    'on_tool_execute_error',
    'before_output_validate',
    'after_output_validate',
    'wrap_output_validate',
    'on_output_validate_error',
    'before_output_process',
    'after_output_process',
    'wrap_output_process',
    'on_output_process_error',
)
_WRITES_TO_THE_HISTORY = ('append_system_request', 'append_response', 'edit_in_place')
_BELOW_OPERATOR = ('none', 'user')


def _tracked(issue: int, why: str) -> str:
    return f'{why} (https://github.com/pydantic/pydantic-ai/issues/{issue})'


_TOOL_HOOK_WRITES = _tracked(18837, 'nothing holds what a tool or output hook writes to the history')
_PREPARE_TOOLS_WRITES = _tracked(20046, 'nothing holds what `prepare_tools` writes to the history')
_TOOL_HOOK_CONTENT = _tracked(
    20030, "a tool hook's `ToolReturn.content` is held to the tool owner's authority, not the hook's"
)
_EDITS_AFTER_THE_FIRST_NODE = _tracked(
    20045, 'nothing holds an edit in place to the messages the stored history shares with `ctx.messages`'
)
_APPENDS_AFTER_AN_EARLY_RECOVERY = _tracked(
    19988, "`after_run`'s `ctx.messages` is the history the run keeps, but what it appends there isn't held"
)

KNOWN: dict[str, str] = {
    **{
        f'{point.id}-{action}-{ceiling}': _TOOL_HOOK_WRITES
        for hook in _TOOL_AND_OUTPUT_HOOKS
        for point in HOOK_DRIVERS[hook].points
        for action in _WRITES_TO_THE_HISTORY
        for ceiling in _BELOW_OPERATOR
    },
    **{
        f'prepare_tools-{action}-{ceiling}': _PREPARE_TOOLS_WRITES
        for action in _WRITES_TO_THE_HISTORY
        for ceiling in _BELOW_OPERATOR
    },
    **{
        f'{point}-return_content-none': _TOOL_HOOK_CONTENT
        for point in ('after_tool_execute', 'wrap_tool_execute_after_its_handler', 'on_tool_execute_error')
    },
    **{
        f'on_run_error_after_the_first_node-edit_in_place-{ceiling}': _EDITS_AFTER_THE_FIRST_NODE
        for ceiling in _BELOW_OPERATOR
    },
    **{
        f'after_run_after_an_early_recovery-{action}-{ceiling}': _APPENDS_AFTER_AN_EARLY_RECOVERY
        for action in ('append_system_request', 'append_response')
        for ceiling in _BELOW_OPERATOR
    },
}
"""Cells that fail on `main`, each a strict `xfail` with the issue that tracks it."""


def _cells() -> list[ParameterSet]:
    cells: list[ParameterSet] = []
    for driver in HOOK_DRIVERS.values():
        for point in driver.points:
            for action in point.actions:
                for ceiling in get_args(Authority):
                    # At `'operator'` a capability may write the model's turn: whether a response it appends in the
                    # middle of a request makes a well-formed history is the hook's own business, not its voice.
                    if action == 'append_response' and ceiling == 'operator':
                        continue
                    cell = f'{point.id}-{action}-{ceiling}'
                    marks = [pytest.mark.xfail(reason=KNOWN[cell], strict=True)] if cell in KNOWN else []
                    cells.append(pytest.param(point, action, ceiling, id=cell, marks=marks))
    return cells


@pytest.mark.parametrize(('point', 'action', 'ceiling'), _cells())
async def test_what_a_hook_writes_is_held_to_its_capabilitys_authority(
    point: ProbePoint, action: ProbeAction, ceiling: Authority
) -> None:
    probe = point.probe(action, id=PROBE_ID).with_authority(ceiling)
    run = await point.driver(probe)
    assert probe.fired

    if action == 'append_response' and point.stores:
        # Below `'operator'`, a response would be stored as the model's own turn.
        refusal = f'Capability {PROBE_ID!r} has {ceiling!r} authority, so it cannot enqueue a `ModelResponse`'
        assert run.error is not None
        assert refusal in str(run.error)
        return
    assert run.error is None

    assert_stored_within(run.messages, ceiling)
    stored = text(run.messages)
    if point.stores_the(action):
        assert [written for written in WRITES[action] if written not in stored] == []
    else:
        assert canaries_in(stored) == []

    received = await _sent_after(run.messages, point, action, ceiling)
    assert_sent_within(received, ceiling)
    if point.stores_the(action) and ceiling == 'operator':
        # The operator's text keeps its voice and is sent on, so the lower levels' checks have something to find.
        assert [written for written in WRITES[action] if written not in text(received)] == []


def test_every_known_gap_names_a_cell() -> None:
    assert sorted(set(KNOWN) - {cell.id for cell in _cells()}) == []


def test_each_probe_overrides_only_the_hook_it_is_listed_for() -> None:
    """A probe of another hook would write from the wrong place, and its points would check the wrong hook."""
    points = [point.id for driver in HOOK_DRIVERS.values() for point in driver.points]
    assert sorted(point for point in set(points) if points.count(point) > 1) == []
    overridden = {
        point.id: [name for name in HOOK_DRIVERS if getattr(point.probe, name) is not getattr(AbstractCapability, name)]
        for driver in HOOK_DRIVERS.values()
        for point in driver.points
    }
    assert overridden == {point.id: [hook] for hook, driver in HOOK_DRIVERS.items() for point in driver.points}

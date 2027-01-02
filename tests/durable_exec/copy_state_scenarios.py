"""Parallel tool calls that change `tool_access='copy'` state under `DBOSDurability`, in a run with a workspace.

`test_dbos_workspace.py` runs these in-process. Run as a module, it kills its own process while the second call of a
`@DBOS.step` tool runs, kills the process that recovers the workflow too, and recovers it again in a third:
`python -m tests.durable_exec.copy_state_scenarios <dir> first|recover-and-kill|recover`.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dbos import DBOS, DBOSConfig, SetWorkflowID

from pydantic_ai import (
    Agent,
    AgentRunResult,
    ModelMessage,
    ModelResponse,
    ModelRetry,
    RunContext,
    TextPart,
    Tool,
    ToolCallPart,
    ToolOutput,
)
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityState,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
)
from pydantic_ai.durable_exec.dbos import DBOSDurability
from pydantic_ai.messages import ToolReturnPart, UserPromptPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.dbos_utils import launch_dbos

from ..workspace_fakes import InMemoryProvider

Kind = Literal['plain', 'step', 'exhaustive', 'step-without-workspace']
"""Whether each tool is itself a `@DBOS.step`, function tools run beside the output tool, or the run has no workspace."""

ToolsOnly = Literal[
    'wrapped', 'wrapper-around-group', 'wrapper-inside-group', 'not-registered', 'key-shared', 'unregistered-twin'
]
"""Where the capability is whose state only the tools of a recovery test change."""


@dataclass
class Notes(AbstractCapability[None]):
    notes = CapabilityState(list[str], tool_access='copy')


@dataclass
class OtherNotes(AbstractCapability[None]):
    notes = CapabilityState(list[str], tool_access='copy')


class ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


Point = Literal['model', 'b', 'output', 'end']


@dataclass
class Crashes:
    """Where the next run of a scenario stops, once."""

    at: Point | None = None
    kill: bool = False
    output_error: BaseException | None = None
    """What the output function raises once the run has recovered."""

    def reached(self, point: Point) -> None:
        if self.at != point:
            return
        self.at = None
        if self.kill:
            os._exit(9)  # pragma: no cover
        raise ProcessCrash


crashes = Crashes()
seen: list[tuple[list[str], list[str]]] = []
"""The two states at each model request that follows tool calls."""
prompts: list[list[str]] = []
"""The user prompts of each model request that follows tool calls."""
ended: list[list[str]] = []
"""The state `after_run` sees at each run's end."""
finished: dict[str, asyncio.Event] = {}
nested_reads: list[object] = []
"""What a tool that runs alone read when a parallel call called it."""


def notes(ctx: RunContext[None], id: str) -> list[str]:
    capability = ctx.capabilities[id]
    assert isinstance(capability, (Notes, OtherNotes))
    return capability.notes(ctx)


def _scenario(prompt: object) -> tuple[str, str]:
    """A prompt names the scenario and the call that writes first."""
    assert isinstance(prompt, str)
    case, first = prompt.split()
    return case, first


_HOOK_CASES = ('before-hook', 'after-hook')
"""The scenarios where a hook around each call changes state, and the tools change none."""


def _note_call(ctx: RunContext[None], call_id: str) -> None:
    """Note the call in a state of its own, so the two calls' changes don't conflict."""
    notes(ctx, 'notes' if call_id == 'a' else 'other').append(call_id)


@dataclass
class _WriteFirst(AbstractCapability[None]):
    """Starts the other call only once the one the prompt names has finished, so their writes have one order."""

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        case, first = _scenario(ctx.prompt)
        if call.tool_call_id not in ('a', 'b', 'c', 'd'):
            return await handler(args)
        done = finished.setdefault(f'{ctx.run_id} {call.tool_call_id}', asyncio.Event())
        # `revisit` runs its four calls one after another, and any other case only the two it names an order for.
        previous = {'b': 'a', 'c': 'b', 'd': 'c'}.get(call.tool_call_id) if case == 'revisit' else first
        if previous is not None and call.tool_call_id != previous:
            await asyncio.wait_for(
                finished.setdefault(f'{ctx.run_id} {previous}', asyncio.Event()).wait(), READINESS_WAIT_TIMEOUT
            )
        try:
            return await handler(args)
        finally:
            done.set()

    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        case, _ = _scenario(ctx.prompt)
        if case == 'before-hook':
            _note_call(ctx, call.tool_call_id)
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: object,
    ) -> object:
        case, _ = _scenario(ctx.prompt)
        if case == 'after' and call.tool_call_id == 'a':
            raise ModelRetry('again')
        if case == 'after-hook':
            _note_call(ctx, call.tool_call_id)
        return result

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if len(request_context.messages) > 1:
            seen.append((list(notes(ctx, 'notes')), list(notes(ctx, 'other'))))
        return request_context

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[object]) -> AgentRunResult[object]:
        ended.append(list(notes(ctx, 'notes')))
        crashes.reached('end')
        return result


def finish(response: int) -> int:
    crashes.reached('output')
    if crashes.output_error is not None:
        raise crashes.output_error
    return response


async def a(ctx: RunContext[None]) -> str:
    case, _ = _scenario(ctx.prompt)
    if case == 'revisit':
        notes(ctx, 'notes')[:] = ['x']
        return 'a'
    if case in _HOOK_CASES:
        return 'a'
    notes(ctx, 'notes').append('a')
    if case == 'enqueue':
        ctx.enqueue('note a')
    if case == 'nested':
        assert ctx.tool_manager is not None
        await ctx.tool_manager.handle_call(ToolCallPart('inner', {}, tool_call_id='inner'))
    if case == 'retry' and ctx.retry == 0:
        raise ModelRetry('again')
    return 'a'


async def b(ctx: RunContext[None]) -> str:
    crashes.reached('b')
    case, _ = _scenario(ctx.prompt)
    if case == 'held':
        assert ctx.tool_manager is not None
        nested_reads.append(await ctx.tool_manager.handle_call(ToolCallPart('alone', {}, tool_call_id='nested')))
        return 'b'
    if case == 'revisit':
        notes(ctx, 'notes')[:] = ['y']
        return 'b'
    if case in _HOOK_CASES:
        return 'b'
    notes(ctx, 'other' if case == 'different' else 'notes').append('b')
    return 'b'


async def c(ctx: RunContext[None]) -> str:
    """Sets the state back to its start, then raises, so this write isn't recorded."""
    notes(ctx, 'notes').clear()
    raise ModelRetry('again')


async def d(ctx: RunContext[None]) -> str:
    notes(ctx, 'notes')[:] = ['x']
    return 'd'


async def inner(ctx: RunContext[None]) -> str:
    notes(ctx, 'notes').append('inner')
    return 'inner'


async def alone(ctx: RunContext[None]) -> list[str]:
    return list(notes(ctx, 'notes'))


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        crashes.reached('model')
        prompts.append(
            [str(part.content) for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
        )
        return ModelResponse(parts=[TextPart('done')])
    prompt = next(part.content for part in messages[0].parts if isinstance(part, UserPromptPart))
    case, _ = _scenario(prompt)
    names = {'alone': ['a', 'b', 'alone'], 'revisit': ['a', 'b', 'c', 'd'], 'lone': ['a']}.get(case, ['a', 'b'])
    calls = [ToolCallPart(name, {}, tool_call_id=name) for name in names]
    if case == 'end':
        calls.append(ToolCallPart('final_result', {'response': 1}, tool_call_id='output'))
    return ModelResponse(parts=calls)


def _agent(kind: Kind, tools: dict[str, Callable[..., object]]) -> Agent[None, str | int]:
    if kind in ('step', 'step-without-workspace'):
        prefix = 'copy_state' if kind == 'step' else 'copy_state_without_workspace'
        tools = {name: DBOS.step(name=f'{prefix}_{name}')(tool) for name, tool in tools.items()}
    workspace: list[AbstractCapability[None]] = []
    if kind != 'step-without-workspace':
        workspace.append(InMemoryProvider('copy_state', in_unit=lambda: DBOS.step_id is not None).capability())
    return Agent(
        FunctionModel(_model),
        name=f'dbos_copy_state_{kind}',
        deps_type=type(None),
        output_type=[str, ToolOutput(finish, name='final_result')],
        end_strategy='exhaustive' if kind == 'exhaustive' else 'graceful',
        tools=[*(Tool(tool, name=name) for name, tool in tools.items()), Tool(inner), Tool(alone, sequential=True)],
        capabilities=[
            *workspace,
            Notes(id='notes'),
            OtherNotes(id='other'),
            _WriteFirst(),
            DBOSDurability[None](),
        ],
    )


agents: dict[Kind, Agent[None, str | int]] = {
    kind: _agent(kind, {'a': a, 'b': b, 'c': c, 'd': d})
    for kind in ('plain', 'step', 'exhaustive', 'step-without-workspace')
}


@DBOS.workflow()
async def copy_state_workflow(kind: Kind, prompt: str) -> list[str]:
    """Run the scenario, and return what the tool that runs alone read, if there is one."""
    result = await agents[kind].run(prompt)
    return [
        str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'alone'
    ]


@DBOS.workflow()
async def copy_state_error_workflow(prompt: str) -> str:
    """Return what the run raised.

    The workflow catches it because DBOS 3.4.0 leaves a resumed workflow that raises `CancelledError` `PENDING`,
    with its result never arriving.
    """
    try:
        await agents['plain'].run(prompt)
    except (ValueError, asyncio.CancelledError) as error:
        return repr(error)
    return 'no error'  # pragma: no cover


async def _main(directory: Path, phase: str) -> None:  # pragma: no cover
    config: DBOSConfig = {
        'name': 'pydantic_copy_state_kill',
        'system_database_url': f'sqlite:///{directory / "dbos.sqlite"}',
        'enable_otlp': False,
    }
    # Set before the launch, which starts recovering.
    if phase == 'recover-and-kill':
        crashes.at, crashes.kill = 'model', True
    launch_dbos(config)
    try:
        if phase == 'first':
            crashes.at, crashes.kill = 'b', True
            with SetWorkflowID('killed'):
                await copy_state_workflow('step', 'same a')
            print(f'UNREACHED {ended}')
        else:
            await (await DBOS.retrieve_workflow_async('killed')).get_result()
            print(f'SEEN {seen[-1][0]}')
    finally:
        DBOS.destroy()


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_main(Path(sys.argv[1]), sys.argv[2]))

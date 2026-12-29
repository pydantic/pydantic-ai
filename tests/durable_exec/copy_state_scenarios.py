"""Parallel tool calls that change `tool_access='copy'` state under `DBOSDurability`, in a run with a workspace.

`test_dbos_workspace.py` runs these in-process. Run as a module, it kills its own process partway through a run, and
a second process recovers the workflow: `python -m tests.durable_exec.copy_state_scenarios <dir> first|recover <kind>`.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dbos import DBOS, DBOSConfig, SetWorkflowID

from pydantic_ai import Agent, ModelMessage, ModelResponse, ModelRetry, RunContext, TextPart, Tool, ToolCallPart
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

Kind = Literal['plain', 'step']
"""Whether each tool is itself a `@DBOS.step`."""


@dataclass
class Notes(AbstractCapability[None]):
    notes = CapabilityState(list[str], tool_access='copy')


@dataclass
class OtherNotes(AbstractCapability[None]):
    notes = CapabilityState(list[str], tool_access='copy')


class ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


@dataclass
class Crashes:
    """Where the next run of a scenario stops, once."""

    at: Literal['model', 'b'] | None = None
    kill: bool = False

    def reached(self, point: Literal['model', 'b']) -> None:
        if self.at != point:
            return
        self.at = None
        if self.kill:
            os._exit(9)  # pragma: no cover
        raise ProcessCrash


crashes = Crashes()
seen: list[tuple[list[str], list[str]]] = []
"""The two states at each model request that follows tool calls."""
finished: dict[str, asyncio.Event] = {}


def notes(ctx: RunContext[None], id: str) -> list[str]:
    capability = ctx.capabilities[id]
    assert isinstance(capability, (Notes, OtherNotes))
    return capability.notes(ctx)


def _scenario(prompt: object) -> tuple[str, str]:
    """A prompt names the scenario and the call that writes first."""
    assert isinstance(prompt, str)
    case, first = prompt.split()
    return case, first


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
    ) -> Any:
        _, first = _scenario(ctx.prompt)
        if call.tool_call_id not in ('a', 'b'):
            return await handler(args)
        done = finished.setdefault(f'{ctx.run_id} {call.tool_call_id}', asyncio.Event())
        if call.tool_call_id != first:
            await asyncio.wait_for(
                finished.setdefault(f'{ctx.run_id} {first}', asyncio.Event()).wait(), READINESS_WAIT_TIMEOUT
            )
        try:
            return await handler(args)
        finally:
            done.set()

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if len(request_context.messages) > 1:
            seen.append((list(notes(ctx, 'notes')), list(notes(ctx, 'other'))))
        return request_context


async def a(ctx: RunContext[None]) -> str:
    notes(ctx, 'notes').append('a')
    case, _ = _scenario(ctx.prompt)
    if case == 'nested':
        assert ctx.tool_manager is not None
        await ctx.tool_manager.handle_call(ToolCallPart('inner', {}, tool_call_id='inner'))
    if case == 'retry' and ctx.retry == 0:
        raise ModelRetry('again')
    return 'a'


async def b(ctx: RunContext[None]) -> str:
    crashes.reached('b')
    case, _ = _scenario(ctx.prompt)
    notes(ctx, 'other' if case == 'different' else 'notes').append('b')
    return 'b'


async def inner(ctx: RunContext[None]) -> str:
    notes(ctx, 'notes').append('inner')
    return 'inner'


async def alone(ctx: RunContext[None]) -> list[str]:
    return list(notes(ctx, 'notes'))


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        crashes.reached('model')
        return ModelResponse(parts=[TextPart('done')])
    prompt = next(part.content for part in messages[0].parts if isinstance(part, UserPromptPart))
    case, _ = _scenario(prompt)
    names = ['a', 'b', 'alone'] if case == 'alone' else ['a', 'b']
    return ModelResponse(parts=[ToolCallPart(name, {}, tool_call_id=name) for name in names])


def _agent(kind: Kind, tools: dict[str, Callable[..., Any]]) -> Agent[None, str]:
    if kind == 'step':
        tools = {name: DBOS.step(name=f'copy_state_{name}')(tool) for name, tool in tools.items()}
    return Agent(
        FunctionModel(_model),
        name=f'dbos_copy_state_{kind}',
        deps_type=type(None),
        tools=[*(Tool(tool, name=name) for name, tool in tools.items()), Tool(inner), Tool(alone, sequential=True)],
        capabilities=[
            InMemoryProvider('copy_state', in_unit=lambda: DBOS.step_id is not None).capability(),
            Notes(id='notes'),
            OtherNotes(id='other'),
            _WriteFirst(),
            DBOSDurability[None](),
        ],
    )


agents: dict[Kind, Agent[None, str]] = {kind: _agent(kind, {'a': a, 'b': b}) for kind in ('plain', 'step')}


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


async def _main(directory: Path, phase: str, kind: Kind) -> None:  # pragma: no cover
    config: DBOSConfig = {
        'name': 'pydantic_copy_state_kill',
        'system_database_url': f'sqlite:///{directory / "dbos.sqlite"}',
        'enable_otlp': False,
    }
    launch_dbos(config)
    try:
        if phase == 'first':
            crashes.at, crashes.kill = 'model', True
            with SetWorkflowID('killed'):
                await copy_state_workflow(kind, 'same a')
        else:
            await (await DBOS.retrieve_workflow_async('killed')).get_result()
            print(f'SEEN {seen[-1][0]}')
    finally:
        DBOS.destroy()


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_main(Path(sys.argv[1]), sys.argv[2], 'step' if sys.argv[3] == 'step' else 'plain'))

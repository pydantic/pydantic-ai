"""Tests for `CodeMode(monty_sandbox=<TurnBackend>)`, which runs every turn on an object the host provides.

The backend here is a local Monty pool whose sessions are checked out for one turn each, as a sandbox that
keeps its state off the agent's process would do. Turns under a durable engine are covered in `test_temporal.py`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.code_mode import (
    CodeModeToolset,
    MontyTurn,
    TurnBackend,
)
from tests.harness.code_mode.local_turn_backend import LocalBackend
from tests.harness.code_mode.repl_store import MemoryReplStore


def _agent(backend: TurnBackend[str], *snippets: str, **capability: Any) -> Agent[str, str]:
    """An agent whose model sends `snippets` to `run_code` in turn, then says 'done'."""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        done = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        if done < len(snippets):
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': snippets[done]})])
        return ModelResponse(parts=[TextPart('done')])

    async def add(a: int, b: int) -> int:
        return a + b

    return Agent(
        FunctionModel(model),
        deps_type=str,
        toolsets=[FunctionToolset(tools=[add], id='math')],
        capabilities=[CodeMode[str](monty_sandbox=backend, **capability)],
    )


def _returns(messages: list[ModelMessage]) -> list[Any]:
    return [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]


async def test_backend_runs_every_turn_and_carries_state_between_them() -> None:
    """Each turn starts from the state the previous one returned, so the REPL survives tool calls and `run_code` calls."""
    backend = LocalBackend()
    agent = _agent(backend, 'total = await add(a=1, b=2)\nprint("added")\ntotal', 'total * 10')
    with capture_run_messages() as messages:
        result = await agent.run('go', deps='the-deps')

    assert result.output == 'done'
    assert _returns(messages) == [{'output': 'added\n', 'result': 3}, 30]
    # Fresh, then a pause at `add` that the sandbox awaits, its result, and the second snippet, each starting
    # from the state the turn before it stored.
    assert [request.resume.kind if request.resume else 'code' for request in backend.requests] == [
        'code',
        'deferred',
        'settled',
        'code',
    ]
    assert backend.requests[0].state is None
    assert all(request.state is not None for request in backend.requests[1:])
    assert backend.deps == ['the-deps'] * 4


async def test_backend_turns_are_cut_to_fit_a_turn() -> None:
    """A backend that returns more than a turn may carry has its turn cut, so it need not do it."""
    backend = LocalBackend()
    agent = _agent(backend, 'print("x" * 2_000_000)')
    with capture_run_messages() as messages:
        await agent.run('go', deps='d')

    printed = _returns(messages)[0]['output']
    assert len(printed) < 1024 * 1024
    assert 'the rest is not shown' in printed


async def test_backend_snippet_errors_reach_the_model_as_retries() -> None:
    """A `failed` turn is the model's to fix: the session state it returned is kept for the next snippet."""
    backend = LocalBackend()
    agent = _agent(backend, 'kept = 1\n1 / 0', 'kept + 1')
    with capture_run_messages() as messages:
        await agent.run('go', deps='d')

    retries = [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
    ]
    assert len(retries) == 1
    assert 'ZeroDivisionError' in str(retries[0].content)
    assert _returns(messages)[-1] == 2


async def test_backend_error_fails_the_run_with_the_error() -> None:
    """A backend that raises, as one whose sandbox is unreachable does, fails the run: the model can't fix it."""
    error = ConnectionError('sandbox unreachable')
    agent = _agent(LocalBackend(error=error), '1 + 1')
    with pytest.raises(ConnectionError) as exc_info:
        await agent.run('go', deps='d')
    assert exc_info.value is error


async def test_backend_cannot_report_that_a_server_stores_no_sessions() -> None:
    """`no_storage` describes a Monty server; there is nothing to fall back to, so the run fails."""
    agent = _agent(LocalBackend(reply=MontyTurn('no_storage')), '1 + 1')
    with pytest.raises(UserError, match='no_storage'):
        await agent.run('go', deps='d')


async def test_backend_has_no_repl_store() -> None:
    """The backend keeps the state between turns, so there is no live REPL for a `repl_store` to save."""
    with pytest.raises(UserError, match='repl_store'):
        _agent(LocalBackend(), '1 + 1', repl_store=MemoryReplStore())
    with pytest.raises(UserError, match='repl_store'):
        CodeModeToolset(FunctionToolset(), monty_sandbox=LocalBackend(), repl_store=MemoryReplStore())


def test_backend_is_recognized_by_its_method() -> None:
    assert isinstance(LocalBackend(), TurnBackend)
    assert not isinstance('https://sandbox.example.com', TurnBackend)
    assert not isinstance(lambda: None, TurnBackend)
    # `replace` keeps the backend: `CodeMode` copies its fields when it builds a run's toolset.
    backend = LocalBackend()
    assert replace(CodeMode[str](monty_sandbox=backend)).monty_sandbox is backend

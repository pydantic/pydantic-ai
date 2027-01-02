"""The warning for a `CodeMode` elapsed-time limit that a durable engine ignores, because it replays the code.

The behavior itself, which engines keep or drop the limit, is covered in `test_code_mode.py`.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Literal

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.code_mode import CodeMode, CodeModeResourceLimits

from .._recording_durability import RecordingDurability

_BUSY = 'total = 0\nfor item in range(100_000):\n    total += item\ntotal'
"""A snippet that runs far longer than a 1 µs elapsed-time limit."""


def _durability(name: str, *, replays: bool) -> RecordingDurability:
    spec = replace(RecordingDurability.engine_spec, engine_name=name, replays_orchestrator_code=replays)

    class Durability(RecordingDurability):
        engine_spec = spec

    return Durability()


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('run_code', {'code': _BUSY})])
    return ModelResponse(parts=[TextPart('done')])


async def _run_with_limit(engine: str, *, replays: bool, limits: CodeModeResourceLimits | Literal['unlimited']) -> None:
    agent = Agent[object, str](
        FunctionModel(_model),
        name='replayed_time_limit_warning',
        capabilities=[CodeMode[object](resource_limits=limits), _durability(engine, replays=replays)],
    )
    await agent.run('go')


async def test_ignored_time_limit_warns_once_per_engine() -> None:
    """The run copies the toolset, so the warning is remembered per engine for the process, not per `CodeMode`."""
    limits: CodeModeResourceLimits = {'max_duration_seconds': 5}
    message = (
        r'`max_duration_seconds` is ignored under Temporal: Code Mode runs in .* code there, '
        r'which is replayed.* Put long-running work in a tool'
    )
    with pytest.warns(UserWarning, match=message):
        await _run_with_limit('Temporal', replays=True, limits=limits)
    await _run_with_limit('Temporal', replays=True, limits=limits)  # warnings are errors here: a repeat would fail

    with pytest.warns(UserWarning, match='ignored under DBOS'):  # another engine warns for itself
        await _run_with_limit('DBOS', replays=True, limits=limits)


async def test_time_limit_that_is_kept_or_unset_does_not_warn() -> None:
    """Nothing is ignored for an engine that keeps the limit, or when no limit was set or `None` or `'unlimited'` asks
    for none.
    """
    await _run_with_limit('Prefect', replays=False, limits={'max_duration_seconds': 5})
    await _run_with_limit('DBOS', replays=True, limits={'max_memory': 64 * 1024 * 1024})
    await _run_with_limit('DBOS', replays=True, limits={'max_duration_seconds': None})  # pyright: ignore[reportArgumentType]
    await _run_with_limit('DBOS', replays=True, limits='unlimited')


async def test_warning_promoted_to_an_error_is_not_remembered() -> None:
    """A warning that raises hasn't been issued, so the next run still announces the dropped limit."""
    limits: CodeModeResourceLimits = {'max_duration_seconds': 5}
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='`max_duration_seconds` is ignored')
        with pytest.raises(UserWarning, match='ignored under Temporal'):
            await _run_with_limit('Temporal', replays=True, limits=limits)
    with pytest.warns(UserWarning, match='ignored under Temporal'):
        await _run_with_limit('Temporal', replays=True, limits=limits)

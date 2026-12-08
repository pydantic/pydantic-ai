"""`CodeMode`'s elapsed-time limit under a durable engine, read from the engine's `replays_orchestrator_code`.

A limit that fires on one execution but not on its replay would make them diverge, so it's turned off only in
durable code the engine replays. Engines that run container code once, such as Prefect and Render Workflows, keep it.
Each fake engine copies one built-in engine's field. The engines' own test modules pin the real values, for
example `tests/durable_exec/test_prefect.py` (`False`) and `tests/durable_exec/test_dbos.py` (`True`), and
`tests/durable_exec/test_durable_exec_compat.py` pins the default (`True`).
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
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


@pytest.mark.parametrize(
    ('engine', 'replays'),
    [
        ('DBOS', True),
        ('AWS Lambda', True),
        ('Absurd', True),
        ('pgtask', True),
        ('Prefect', False),
        ('Render Workflows', False),
    ],
)
async def test_elapsed_time_limit_applies_only_where_durable_code_is_not_replayed(engine: str, replays: bool) -> None:
    """A unit test, since a recorded run can't show which limits the sandbox was given."""
    agent = Agent[object, str](
        FunctionModel(_model),
        name='replayed_time_limit',
        deps_type=type(None),
        capabilities=[
            CodeMode[object](resource_limits={'max_duration_seconds': 1e-6}),
            _durability(engine, replays=replays),
        ],
    )

    # A warning on a keeping engine would error here: the suite turns warnings into errors.
    with pytest.warns(UserWarning, match='`max_duration_seconds` is ignored') if replays else nullcontext():
        messages = (await agent.run('go')).all_messages()

    request = messages[2]
    assert isinstance(request, ModelRequest)
    [part] = request.parts
    assert isinstance(part, ToolReturnPart)
    assert (part.outcome == 'retried') is not replays


async def _run_with_limit(engine: str, *, replays: bool, limits: CodeModeResourceLimits) -> None:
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
    """Nothing is ignored for an engine that keeps the limit, or when no limit was set or `None` asks for none."""
    await _run_with_limit('Prefect', replays=False, limits={'max_duration_seconds': 5})
    await _run_with_limit('DBOS', replays=True, limits={'max_memory': 64 * 1024 * 1024})
    await _run_with_limit('DBOS', replays=True, limits={'max_duration_seconds': None})  # pyright: ignore[reportArgumentType]

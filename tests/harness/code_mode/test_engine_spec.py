"""How `CodeMode` runs Monty in workflow code, read from the durable engine's `DurabilityEngineSpec`.

Each fake engine below copies the orchestrator-code fields of one built-in engine, whose own test module
pins the real values:

- `replays_orchestrator_code=True` turns off the elapsed-time limit.
- `thread_wakeable_loop=False` sends every Monty call through a blocking portal.
- An engine that replays code on a loop Monty's thread can't wake, and doesn't stop code that blocks
  (`bounds_blocking_orchestrator_code=False`), refuses snippets in workflow code: only Azure Durable Task.
"""

from __future__ import annotations

import threading
from contextlib import nullcontext
from dataclasses import dataclass, replace

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.code_mode import CodeMode, CodeModeResourceLimits
from pydantic_ai_harness.code_mode._toolset import in_durable_execution

from .._recording_durability import RecordingDurability
from .stored_sessions import SERVER, stored_session_pool

_BUSY = 'total = 0\nfor item in range(100_000):\n    total += item\ntotal'
"""A snippet that runs far longer than a 1 µs elapsed-time limit."""


@dataclass(frozen=True)
class _Engine:
    name: str
    replays: bool
    wakeable: bool
    bounded: bool

    def durability(self) -> RecordingDurability:
        spec = replace(
            RecordingDurability.engine_spec,
            engine_name=self.name,
            replays_orchestrator_code=self.replays,
            thread_wakeable_loop=self.wakeable,
            bounds_blocking_orchestrator_code=self.bounded,
        )

        class Durability(RecordingDurability):
            engine_spec = spec

        return Durability()


_AZURE = _Engine('Azure Durable Task', replays=True, wakeable=False, bounded=False)
_ENGINES = [
    _Engine('Temporal', replays=True, wakeable=False, bounded=True),
    _AZURE,
    _Engine('DBOS', replays=True, wakeable=True, bounded=False),
    _Engine('AWS Lambda', replays=True, wakeable=True, bounded=False),
    _Engine('Absurd', replays=True, wakeable=True, bounded=False),
    _Engine('pgtask', replays=True, wakeable=True, bounded=False),
    _Engine('Prefect', replays=False, wakeable=True, bounded=False),
    _Engine('Render Workflows', replays=False, wakeable=True, bounded=False),
]
_ALLOWED = [pytest.param(engine, id=engine.name) for engine in _ENGINES if engine is not _AZURE]


class _ReplayDiverged(Exception):
    """What the wrapped fake engine fails a diverged replay with, as DBOS raises `DBOSUnexpectedStepError`."""


class _DivergingDurability(RecordingDurability):
    engine_spec = replace(
        RecordingDurability.engine_spec,
        engine_name='DBOS',
        replays_orchestrator_code=True,
        nondeterminism_error_types=(_ReplayDiverged,),
    )


def _portal_threads() -> list[str]:
    """Names of the live `anyio` blocking-portal threads.

    `anyio` names them `asyncio-portal-<id>`, or `Thread-<n> (run_blocking_portal)` in older versions.
    """
    return [thread.name for thread in threading.enumerate() if 'portal' in thread.name]


def _agent(
    code: str,
    code_mode: CodeMode[None],
    capabilities: list[AbstractCapability[object]],
    portals: list[list[str]] | None = None,
) -> Agent[None, str]:
    """An agent that runs `code` once through `run_code`.

    The snippet can call `probe()`, which appends the portal threads open while the snippet waits on it to `portals`.
    """

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model), name='engine_spec', deps_type=type(None), capabilities=[code_mode, *capabilities]
    )

    @agent.tool_plain
    def probe() -> str:
        """Report the portal threads open while the snippet waits on this call."""
        assert portals is not None, 'only a snippet run with `portals` calls `probe()`'
        portals.append(_portal_threads())
        return 'probed'

    return agent


def _run_code_part(messages: list[ModelMessage]) -> ToolReturnPart:
    request = messages[2]
    assert isinstance(request, ModelRequest)
    [part] = request.parts
    assert isinstance(part, ToolReturnPart)
    return part


async def _run_code(
    code: str,
    engine: _Engine,
    *,
    resource_limits: CodeModeResourceLimits | None = None,
    portals: list[list[str]] | None = None,
) -> ToolReturnPart:
    """Run `code` once through `run_code` in `engine`'s workflow code, and return what the model got back."""
    agent = _agent(code, CodeMode[None](resource_limits=resource_limits), [engine.durability()], portals)
    return _run_code_part((await agent.run('go')).all_messages())


class TestCodeModeEngineSpec:
    @pytest.mark.parametrize('engine', [pytest.param(engine, id=engine.name) for engine in _ENGINES])
    async def test_refuses_snippets_only_where_they_could_block_workflow_code_forever(self, engine: _Engine) -> None:
        """Only an engine that replays code on a loop Monty's thread can't wake, and doesn't stop code that blocks, refuses.

        A local sandbox can't run turns as durable operations, so the snippet would run in workflow code.
        """
        if engine is _AZURE:
            with pytest.raises(UserError, match="`CodeMode` can't run snippets in this Azure Durable Task journal"):
                await _run_code('1 + 1', engine)
        else:
            part = await _run_code('1 + 1', engine)
            assert part.outcome != 'retried'
            assert part.content == 2

    @pytest.mark.parametrize('engine', _ALLOWED)
    async def test_replayed_workflow_code_has_no_elapsed_time_limit(self, engine: _Engine) -> None:
        """A limit that fires on one execution but not its replay would make them diverge."""
        with pytest.warns(UserWarning, match='ignored') if engine.replays else nullcontext():
            part = await _run_code(_BUSY, engine, resource_limits={'max_duration_seconds': 1e-6})

        assert (part.outcome == 'retried') is not engine.replays

    @pytest.mark.parametrize('engine', _ALLOWED)
    async def test_a_set_time_limit_that_replayed_code_ignores_warns_once(self, engine: _Engine) -> None:
        """The user's limit is dropped for replay, so say so, but only once per engine per process."""
        limits: CodeModeResourceLimits = {'max_duration_seconds': 5}
        if not engine.replays:
            await _run_code('1 + 1', engine, resource_limits=limits)  # applies there: no warning (errors if one)
            return
        message = (
            rf'`max_duration_seconds` is ignored under {engine.name}: Code Mode runs in .* code there, '
            r'which is replayed.* Put long-running work in a tool'
        )
        with pytest.warns(UserWarning, match=message):
            await _run_code('1 + 1', engine, resource_limits=limits)
        await _run_code('1 + 1', engine, resource_limits=limits)  # warning filter is "error": would raise

    async def test_the_default_time_limit_and_an_explicit_none_do_not_warn(self) -> None:
        engine = _ENGINES[0]
        await _run_code('1 + 1', engine)
        await _run_code('1 + 1', engine, resource_limits={'max_memory': 64 * 1024 * 1024})
        await _run_code('1 + 1', engine, resource_limits={'max_duration_seconds': None})  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize('engine', _ALLOWED)
    async def test_an_unwakeable_loop_calls_monty_through_the_portal(self, engine: _Engine) -> None:
        """The portal is open while a nested tool runs only when Monty's calls go through it."""
        portals: list[list[str]] = []
        part = await _run_code('await probe()', engine, portals=portals)

        assert part.outcome != 'retried'
        assert len(portals) == 1
        assert bool(portals[0]) is not engine.wakeable

    @pytest.mark.parametrize('engine', _ALLOWED)
    async def test_turns_run_as_activities_only_where_monty_needs_the_portal(self, engine: _Engine) -> None:
        """Only there does the workflow thread block for as long as a snippet runs, so elsewhere turns stay in workflow code."""
        durability = engine.durability()
        agent = _agent('await probe()', CodeMode[None](monty_sandbox=stored_session_pool), [durability], [])

        SERVER.reset()
        try:
            result = await agent.run('go')
        finally:
            SERVER.reset()

        assert _run_code_part(result.all_messages()).outcome != 'retried'
        assert any(name.endswith('monty_turn') for name, _ in durability.calls) is not engine.wakeable

    async def test_a_wrapped_engine_counts_as_durable_for_every_check(self) -> None:
        """A durability capability wrapped by `prefix_tools()` is still the run's engine for every check.

        Code Mode sees it as durable execution, which turns off speculation and the REPL store, drops the
        elapsed-time limit because the engine replays, and fails the run with its nondeterminism error.
        """
        durable: list[bool] = []
        code = f'await record()\n{_BUSY}'
        agent = _agent(
            code,
            CodeMode[None](resource_limits={'max_duration_seconds': 1e-6}),
            [_DivergingDurability().prefix_tools('p')],
        )

        @agent.tool
        def record(ctx: RunContext[None]) -> str:
            """Record whether Code Mode sees durable execution."""
            durable.append(in_durable_execution(ctx))
            return 'recorded'

        with pytest.warns(UserWarning, match='ignored under DBOS'):
            part = _run_code_part((await agent.run('go')).all_messages())

        assert durable == [True]
        assert part.outcome != 'retried'
        assert part.content == 4_999_950_000

    async def test_a_wrapped_engine_fails_the_run_on_a_diverged_replay(self) -> None:
        """The snippet can't catch the engine's nondeterminism error and carry on from a diverged replay."""
        code = 'try:\n    await diverge()\nexcept Exception:\n    pass'
        agent = _agent(code, CodeMode[None](), [_DivergingDurability().prefix_tools('p')])

        @agent.tool_plain
        def diverge() -> str:
            """Fail as a diverged replay does."""
            raise _ReplayDiverged('step mismatch')

        with pytest.raises(_ReplayDiverged, match='step mismatch'):
            await agent.run('go')

    @pytest.mark.parametrize('passed_for_run', [pytest.param(False, id='on-agent'), pytest.param(True, id='for-run')])
    @pytest.mark.parametrize('wrapped', [pytest.param(False, id='bare'), pytest.param(True, id='wrapped')])
    async def test_a_durability_capability_runs_turns_as_activities_wherever_it_is_attached(
        self, passed_for_run: bool, wrapped: bool
    ) -> None:
        """A durability capability decides how snippets run on the agent or for the run, bare or wrapped.

        Where a snippet could block workflow code forever, each turn must run as a durable operation,
        where `max_duration_seconds` applies, instead of in workflow code with no limit.
        """
        durability = _AZURE.durability()
        # `ctx.capabilities` lists a wrapper such as `prefix_tools()`; the engine inside still binds operations.
        engine: AbstractCapability[object] = durability.prefix_tools('p') if wrapped else durability
        portals: list[list[str]] = []
        agent = _agent(
            'await probe()',
            CodeMode[None](monty_sandbox=stored_session_pool),
            [] if passed_for_run else [engine],
            portals,
        )

        SERVER.reset()
        try:
            result = await agent.run('go', capabilities=[engine] if passed_for_run else None)
        finally:
            SERVER.reset()

        assert _run_code_part(result.all_messages()).outcome != 'retried'
        # Each turn ran as a durable operation, so no Monty call went through a portal in workflow code.
        assert any(name.endswith('monty_turn') for name, _ in durability.calls)
        assert portals == [[]]

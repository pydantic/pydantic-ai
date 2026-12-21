"""Live foreground tool-call activity rows: elapsed time, output tail, nested `run_code` calls, and quiet-for.

Not VCR tests: they exercise `ToolActivityTracker` and `SessionRuntime` offline with synthetic events and `FunctionModel`.
"""

import asyncio
import io
from collections.abc import AsyncIterator
from pathlib import Path

from rich.console import Console
from rich.text import Text

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    FunctionToolset,
    ModelMessage,
    PartStartEvent,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.sandbox_calls import (
    DelegationCallStartedEvent,
    DelegationToolCallEvent,
    SandboxCallFinishedEvent,
    SandboxCallStartedEvent,
)
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.tool_activity import QUIET_AFTER, TOOL_PANEL_DELAY, ToolActivityTracker
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.live_tools import live_tools


def _plain(rows: tuple[str, ...]) -> list[str]:
    return [Text.from_ansi(row).plain for row in rows]


def test_shell_tool_row_tracks_delay_tail_carriage_return_quiet_and_finish() -> None:
    now = [100.0]
    tracker = ToolActivityTracker(clock=lambda: now[0])

    tracker.observe(
        FunctionToolCallEvent(part=ToolCallPart('shell', {'command': 'make test\n# extra'}, tool_call_id='c1'))
    )
    # Duplicate call_id is ignored while active.
    tracker.observe(FunctionToolCallEvent(part=ToolCallPart('shell', {'command': 'ignored'}, tool_call_id='c1')))
    tracker.observe(CommandStartedEvent(tool_call_id='c1', command='make test\necho done', pid=10))
    # Unrelated and delegation events do not create foreground tool rows.
    tracker.observe(PartStartEvent(index=0, part=TextPart('hi')))
    tracker.observe(DelegationToolCallEvent(part=ToolCallPart('delegate', {}, tool_call_id='del1')))
    tracker.observe(DelegationCallStartedEvent(call=ToolCallPart('delegate', {}, tool_call_id='rc1__d1')))

    # Hidden before `TOOL_PANEL_DELAY` to avoid flicker on fast calls.
    assert tracker.rows('⠦') == ()
    now[0] += TOOL_PANEL_DELAY - 0.1
    assert tracker.rows('⠦') == ()

    now[0] = 100.0 + TOOL_PANEL_DELAY
    assert _plain(tracker.rows('⠦')) == ['⠦ shell make test · 1s']

    # Streams masked output chunks, sanitising escapes, counting lines, and handling `\r` overwrites.
    now[0] = 105.0
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text=''))
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text='old\rprogress 50%\n'))
    assert _plain(tracker.rows('⠦')) == ['⠦ shell make test · 5s · progress 50% · 1 line']

    now[0] = 234.0
    long_line = 'tests/test_foo.py::test_bar PASSED ' + ('x' * 200)
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text=f'\x1b[31m{long_line}\x1b[0m\n   \npartial'))
    rows = _plain(tracker.rows('⠦'))
    assert len(rows) == 1
    assert rows[0].startswith('⠦ shell make test · 2m 14s · \\x1b[31mtests/test_foo.py::test_bar PASSED ')
    assert '… · 3 lines' in rows[0]

    # Once `QUIET_AFTER` elapses without output, the tail switches to `quiet <duration>`.
    now[0] = 234.0 + QUIET_AFTER + 30.0
    assert _plain(tracker.rows('⠦')) == ['⠦ shell make test · 2m 59s · quiet 45s · 3 lines']

    # `CommandFinishedEvent` flushes any partial line, and `FunctionToolResultEvent` removes the call.
    now[0] = 235.0
    tracker.observe(
        CommandFinishedEvent(
            tool_call_id='c1', pid=10, exit_code=0, output_path='/tmp/out', status_path='/tmp/status', truncated=False
        )
    )
    assert 'partial' in _plain(tracker.rows('⠦'))[0]

    # Excluded (backgrounded) call IDs are omitted from foreground rows.
    assert tracker.rows('⠦', exclude={'c1'}) == ()

    tracker.observe(FunctionToolResultEvent(part=ToolReturnPart('shell', 'ok', tool_call_id='c1')))
    assert tracker.rows('⠦') == ()


def test_run_code_shows_current_nested_call_and_nested_shell_tail() -> None:
    now = [10.0]
    tracker = ToolActivityTracker(clock=lambda: now[0])

    tracker.observe(FunctionToolCallEvent(part=ToolCallPart('run_code', {'code': 'print(1)'}, tool_call_id='rc1')))
    now[0] = 20.0
    assert _plain(tracker.rows('⠦')) == ['⠦ run_code · 10s']

    # Nested non-shell call inside `run_code`.
    tracker.observe(
        SandboxCallStartedEvent(call=ToolCallPart('read_file', {'path': 'src/app.py'}, tool_call_id='rc1__1'))
    )
    assert _plain(tracker.rows('⠦')) == ['⠦ run_code · 10s · read_file src/app.py']
    tracker.observe(SandboxCallFinishedEvent(result=ToolReturnPart('read_file', 'ok', tool_call_id='rc1__1')))
    assert _plain(tracker.rows('⠦')) == ['⠦ run_code · 10s']

    # Nested shell call inside `run_code` updates tail and line count on the parent `run_code` row.
    tracker.observe(
        SandboxCallStartedEvent(
            call=ToolCallPart('shell', {'command': 'python3 scripts/migrate.py'}, tool_call_id='rc1__2')
        )
    )
    tracker.observe(CommandStartedEvent(tool_call_id='rc1__2', command='python3 scripts/migrate.py', pid=99))
    now[0] = 407.0
    tracker.observe(CommandOutputEvent(tool_call_id='rc1__2', text='migrated batch 1\nmigrated batch 2\n'))
    assert _plain(tracker.rows('⠦')) == [
        '⠦ run_code · 6m 37s · shell python3 scripts/migrate.py · migrated batch 2 · 2 lines'
    ]

    # Standalone `CommandStartedEvent` without prior `FunctionToolCallEvent` and fallback `tool_call_id=None`.
    tracker.observe(SandboxCallFinishedEvent(result=ToolReturnPart('shell', 'ok', tool_call_id='rc1__2')))
    tracker.observe(FunctionToolResultEvent(part=ToolReturnPart('run_code', 'ok', tool_call_id='rc1')))
    tracker.observe(CommandStartedEvent(tool_call_id=None, command='ignored', pid=1))
    tracker.observe(CommandStartedEvent(tool_call_id='direct_sh', command='   \n  ', pid=2))
    tracker.observe(CommandOutputEvent(tool_call_id=None, text='only active shell\n'))
    now[0] += TOOL_PANEL_DELAY
    assert _plain(tracker.rows('⠦')) == ['⠦ shell · 1s · only active shell · 1 line']
    tracker.clear()
    assert tracker.rows('⠦') == ()


def test_nested_events_for_unknown_parent_are_ignored() -> None:
    tracker = ToolActivityTracker(clock=lambda: 0.0, delay=0.0)
    tracker.observe(SandboxCallStartedEvent(call=ToolCallPart('shell', {'command': 'ls'}, tool_call_id='missing__1')))
    tracker.observe(SandboxCallFinishedEvent(result=ToolReturnPart('shell', 'ok', tool_call_id='missing__1')))
    assert tracker.rows('⠦') == ()


async def test_session_runtime_wires_tool_activity_and_excludes_backgrounded_calls(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        if any('tool-done' in str(msg) for msg in messages):
            yield 'finished'
            return
        yield {0: DeltaToolCall(name='shell', json_args='{"command": "make check"}', tool_call_id='call_live')}

    class FakeShell(AbstractCapability[None]):
        def get_toolset(self) -> FunctionToolset[None]:
            toolset: FunctionToolset[None] = FunctionToolset()

            @toolset.tool
            async def shell(ctx: RunContext[None], command: str) -> str:
                await ctx.emit(CommandStartedEvent(tool_call_id=ctx.tool_call_id, command=command, pid=7))
                await ctx.emit(CommandOutputEvent(tool_call_id=ctx.tool_call_id, text='running suite\n'))
                started.set()
                await release.wait()
                return 'tool-done'

            return toolset

    agent = Agent(FunctionModel(stream_function=stream), deps_type=type(None), capabilities=[FakeShell()])
    runtime = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False, width=100),
        settings=Settings(model=None, permissions='full', tool_output=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )
    now = [0.0]
    runtime.tool_activity.clock = lambda: now[0]
    observed_output = asyncio.Event()
    original_observe = runtime.tool_activity.observe

    def track_observe(event: AgentStreamEvent) -> None:
        original_observe(event)
        if isinstance(event, CommandOutputEvent):
            observed_output.set()

    runtime.tool_activity.observe = track_observe  # type: ignore[method-assign]

    async with runtime.process, agent:
        turn_task = asyncio.create_task(runtime.run_turn(TurnStart(text='check')))
        await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await asyncio.wait_for(observed_output.wait(), timeout=READINESS_WAIT_TIMEOUT)
        now[0] = TOOL_PANEL_DELAY + 2.0
        rows = _plain(runtime.tool_activity_rows('⠦'))
        assert rows == ['⠦ shell make check · 3s · running suite · 1 line']

        # Once a call is backgrounded in `RunningCalls`, `tool_activity_rows` excludes it so it never duplicates.
        assert runtime.tasks.calls is not None
        async with live_tools(
            ('call_live', 'shell'), calls=runtime.tasks.calls, conversation_id=runtime.session.summary.id
        ):
            assert runtime.tasks.promote() == 'Moved `shell` to background.'
            assert runtime.tool_activity_rows('⠦') == ()

        release.set()
        outcome = await asyncio.wait_for(turn_task, timeout=READINESS_WAIT_TIMEOUT)
        assert outcome.outcome == 'completed', outcome.error
        assert runtime.tool_activity_rows('⠦') == ()

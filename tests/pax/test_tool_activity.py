"""Live foreground tool-call activity rows: elapsed time, output tail, nested `run_code` calls, and quiet-for.

Not VCR tests: they exercise `ToolActivityTracker`, `Tasks.rows`, and `SessionRuntime` offline with `FunctionModel`.
"""

import asyncio
import io
from collections.abc import AsyncIterator
from pathlib import Path

from rich.console import Console
from rich.text import Text
from termflow.tui.layout import truncate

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
from pydantic_ai_harness.background_tools import RunningCalls
from pydantic_ai_harness.shell import (
    CommandFinishedEvent,
    CommandOutputEvent,
    CommandProgressEvent,
    CommandStartedEvent,
)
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
from pydantic_ai_pax.runtime.tasks import TOOL_HINT_DELAY
from pydantic_ai_pax.runtime.tool_activity import QUIET_AFTER, ToolActivityTracker
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.live_tools import live_tools, tasks_with


def _plain(rows: tuple[str, ...]) -> list[str]:
    return [Text.from_ansi(row).plain for row in rows]


def test_shell_activity_strips_sgr_prefers_live_cr_tail_tracks_quiet_and_renamed_shell() -> None:
    now = [100.0]
    tracker = ToolActivityTracker(clock=lambda: now[0])

    # Renamed shell tool works purely from `Command*Event`, with no hardcoded `'shell'` name check.
    tracker.observe(
        FunctionToolCallEvent(part=ToolCallPart('run_bash', {'command': 'make test\n# extra'}, tool_call_id='c1'))
    )
    tracker.observe(CommandStartedEvent(tool_call_id='c1', command='make test\necho done', pid=10))
    # Unrelated and delegation events do not mutate tool activity.
    tracker.observe(PartStartEvent(index=0, part=TextPart('hi')))
    tracker.observe(DelegationToolCallEvent(part=ToolCallPart('delegate', {}, tool_call_id='del1')))
    tracker.observe(DelegationCallStartedEvent(call=ToolCallPart('delegate', {}, tool_call_id='rc1__d1')))

    assert (
        Text.from_ansi(
            tracker.format_foreground_row('c1', 'run_bash', glyph='⠦', elapsed=1.5, now=101.5, inline_hint=True)
        ).plain
        == '⠦ run_bash make test · 1s · Ctrl+B background'
    )

    # Streams masked output chunks, stripping SGR colour sequences and preferring live `\r` pending progress.
    now[0] = 105.0
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text=''))
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text='starting\nprogress 50%\rprogress 90%\r'))
    assert (
        Text.from_ansi(tracker.format_foreground_row('c1', 'run_bash', glyph='⠦', elapsed=5.0, now=now[0])).plain
        == '⠦ run_bash make test · 5s · progress 90% · 1 line'
    )

    # SGR codes are stripped before clipping so ANSI bytes neither leak into text nor eat the tail budget.
    now[0] = 234.0
    long_line = 'tests/test_foo.py::test_bar PASSED ' + ('x' * 200)
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text=f'\n\x1b[31m{long_line}\x1b[0m\n   \npartial'))
    row = Text.from_ansi(tracker.format_foreground_row('c1', 'run_bash', glyph='⠦', elapsed=134.0, now=now[0])).plain
    assert row == '⠦ run_bash make test · 2m 14s · partial · 4 lines'
    # Flush partial via newline of spaces and verify the long coloured line was stored plain without ANSI escapes.
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text='\x1b[32m\n\x1b[0m'))
    # Next chunk has a coloured completed line followed by blank lines so `last_line` is displayed.
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text=f'\x1b[31m{long_line}\x1b[0m\n   \n'))
    plain_row = Text.from_ansi(
        tracker.format_foreground_row('c1', 'run_bash', glyph='⠦', elapsed=134.0, now=now[0])
    ).plain
    assert plain_row.startswith('⠦ run_bash make test · 2m 14s · tests/test_foo.py::test_bar PASSED ')
    assert '\x1b' not in plain_row and '\\x1b' not in plain_row
    assert '… · 7 lines' in plain_row

    # Once `QUIET_AFTER` elapses without output, the tail switches to `quiet <duration>`.
    now[0] = 234.0 + QUIET_AFTER + 30.0
    assert (
        Text.from_ansi(tracker.format_foreground_row('c1', 'run_bash', glyph='⠦', elapsed=179.0, now=now[0])).plain
        == '⠦ run_bash make test · 2m 59s · quiet 45s · 7 lines'
    )

    # `CommandFinishedEvent` flushes any partial line, counting it when `line_count` is None and adopting authoritative `line_count` when set.
    now[0] = 235.0
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text='final chunk'))
    tracker.observe(
        CommandFinishedEvent(
            tool_call_id='c1', pid=10, exit_code=0, output_path='/tmp/out', status_path='/tmp/status', truncated=False
        )
    )
    assert (
        Text.from_ansi(tracker.format_foreground_row('c1', 'run_bash', glyph='⠦', elapsed=135.0, now=now[0])).plain
        == '⠦ run_bash make test · 2m 15s · final chunk · 8 lines'
    )
    # Authoritative `line_count` replaces the local count; whitespace pending does not overwrite `last_line`.
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text='   '))
    tracker.observe(
        CommandFinishedEvent(
            tool_call_id='c1',
            pid=10,
            exit_code=0,
            output_path='/tmp/out',
            status_path='/tmp/status',
            truncated=False,
            line_count=12,
        )
    )
    assert (
        Text.from_ansi(tracker.format_foreground_row('c1', 'run_bash', glyph='⠦', elapsed=135.0, now=now[0])).plain
        == '⠦ run_bash make test · 2m 15s · final chunk · 12 lines'
    )
    # `CommandFinishedEvent` with no pending line and `line_count=None` leaves the count unchanged.
    tracker.observe(
        CommandFinishedEvent(
            tool_call_id='c1', pid=10, exit_code=0, output_path='/tmp/out', status_path='/tmp/status', truncated=False
        )
    )
    assert (
        Text.from_ansi(tracker.format_foreground_row('c1', 'run_bash', glyph='⠦', elapsed=135.0, now=now[0])).plain
        == '⠦ run_bash make test · 2m 15s · final chunk · 12 lines'
    )

    tracker.observe(FunctionToolResultEvent(part=ToolReturnPart('run_bash', 'ok', tool_call_id='c1')))
    assert (
        Text.from_ansi(tracker.format_foreground_row('c1', 'run_bash', glyph='⠦', elapsed=135.0, now=now[0])).plain
        == '⠦ run_bash · 2m 15s'
    )


def test_the_inline_hint_survives_a_long_tail_on_a_narrow_row() -> None:
    tracker = ToolActivityTracker(clock=lambda: 0.0)
    tracker.observe(FunctionToolCallEvent(part=ToolCallPart('shell', {'command': 'make test'}, tool_call_id='c1')))
    tracker.observe(CommandStartedEvent(tool_call_id='c1', command='make test', pid=10))
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text='x' * 300 + '\n'))
    row = tracker.format_foreground_row('c1', 'shell', glyph='⠦', elapsed=3.0, now=0.0, inline_hint=True)
    assert Text.from_ansi(truncate(row, 60)).plain.startswith('⠦ shell make test · 3s · Ctrl+B background · xxx')


def test_progress_past_the_output_budget_keeps_a_busy_command_from_reading_quiet() -> None:
    now = [0.0]
    tracker = ToolActivityTracker(clock=lambda: now[0])
    tracker.observe(FunctionToolCallEvent(part=ToolCallPart('shell', {'command': 'make test'}, tool_call_id='c1')))
    tracker.observe(CommandStartedEvent(tool_call_id='c1', command='make test', pid=10))
    tracker.observe(CommandOutputEvent(tool_call_id='c1', text='ok 1\nok 2\n'))

    def row() -> str:
        return Text.from_ansi(tracker.format_foreground_row('c1', 'shell', glyph='⠦', elapsed=now[0], now=now[0])).plain

    # Past the harness's event budget only progress arrives: the frozen tail gives way and the count is a floor.
    now[0] = QUIET_AFTER * 3
    tracker.observe(CommandProgressEvent(tool_call_id='c1', log_bytes=40_000))
    tracker.observe(CommandProgressEvent(tool_call_id='unknown', log_bytes=1))
    assert row() == '⠦ shell make test · 45s · output paused · 2+ lines'
    # Once the log stops growing, `quiet` still flags a stalled command.
    now[0] += QUIET_AFTER
    assert row() == '⠦ shell make test · 1m · quiet 15s · 2+ lines'
    # The authoritative count at the end replaces the floor.
    tracker.observe(
        CommandFinishedEvent(
            tool_call_id='c1', pid=10, exit_code=0, output_path='/o', status_path='/s', truncated=True, line_count=900
        )
    )
    assert row() == '⠦ shell make test · 1m · quiet 15s · 900 lines'


def test_run_code_nested_calls_and_eager_nested_reconciliation() -> None:
    now = [10.0]
    tracker = ToolActivityTracker(clock=lambda: now[0])

    # Eager nested call arriving BEFORE parent `FunctionToolCallEvent` is retained and reconciled under the parent.
    tracker.observe(
        SandboxCallStartedEvent(
            call=ToolCallPart('shell', {'command': 'python3 scripts/migrate.py'}, tool_call_id='rc1__1')
        )
    )
    tracker.observe(CommandStartedEvent(tool_call_id='rc1__1', command='python3 scripts/migrate.py', pid=99))
    tracker.observe(FunctionToolCallEvent(part=ToolCallPart('run_code', {'code': 'print(1)'}, tool_call_id='rc1')))
    now[0] = 407.0
    tracker.observe(CommandOutputEvent(tool_call_id='rc1__1', text='migrated batch 1\nmigrated batch 2\n'))
    assert (
        Text.from_ansi(tracker.format_foreground_row('rc1', 'run_code', glyph='⠦', elapsed=397.0, now=now[0])).plain
        == '⠦ run_code · 6m 37s · shell python3 scripts/migrate.py · migrated batch 2 · 2 lines'
    )
    # Finishing the eager nested shell clears nested state cleanly without leaving any standalone entry.
    tracker.observe(SandboxCallFinishedEvent(result=ToolReturnPart('shell', 'ok', tool_call_id='rc1__1')))
    assert (
        Text.from_ansi(tracker.format_foreground_row('rc1', 'run_code', glyph='⠦', elapsed=397.0, now=now[0])).plain
        == '⠦ run_code print(1) · 6m 37s'
    )

    # Nested non-shell call inside `run_code`.
    tracker.observe(
        SandboxCallStartedEvent(call=ToolCallPart('read_file', {'path': 'src/app.py'}, tool_call_id='rc1__2'))
    )
    assert (
        Text.from_ansi(tracker.format_foreground_row('rc1', 'run_code', glyph='⠦', elapsed=397.0, now=now[0])).plain
        == '⠦ run_code · 6m 37s · read_file src/app.py'
    )
    # Unrelated finish / malformed IDs without `__` or unknown parent are ignored cleanly.
    tracker.observe(SandboxCallStartedEvent(call=ToolCallPart('read_file', {}, tool_call_id='no_parent')))
    tracker.observe(SandboxCallFinishedEvent(result=ToolReturnPart('read_file', 'ok', tool_call_id='missing__1')))
    tracker.observe(SandboxCallFinishedEvent(result=ToolReturnPart('read_file', 'ok', tool_call_id='rc1__wrong')))
    # A provider ID with a non-numeric `__` suffix is a top-level call, not one nested in `rc1`.
    tracker.observe(SandboxCallStartedEvent(call=ToolCallPart('read_file', {}, tool_call_id='rc1__wrong')))
    tracker.observe(SandboxCallFinishedEvent(result=ToolReturnPart('read_file', 'ok', tool_call_id='rc1__2')))
    assert (
        Text.from_ansi(tracker.format_foreground_row('rc1', 'run_code', glyph='⠦', elapsed=397.0, now=now[0])).plain
        == '⠦ run_code print(1) · 6m 37s'
    )

    # Concurrent nested shell calls keep isolated output buffers; finishing the newer one reveals the still-running earlier one.
    tracker.observe(SandboxCallStartedEvent(call=ToolCallPart('shell', {'command': 'pytest a'}, tool_call_id='rc1__7')))
    tracker.observe(CommandStartedEvent(tool_call_id='rc1__7', command='pytest a', pid=101))
    tracker.observe(CommandOutputEvent(tool_call_id='rc1__7', text='a line 1\n'))
    tracker.observe(CommandStartedEvent(tool_call_id='rc1__8', command='pytest b', pid=102))
    tracker.observe(CommandOutputEvent(tool_call_id='rc1__8', text='b line 1\n'))
    tracker.observe(CommandOutputEvent(tool_call_id='rc1__7', text='a line 2\n'))
    assert (
        Text.from_ansi(tracker.format_foreground_row('rc1', 'run_code', glyph='⠦', elapsed=397.0, now=now[0])).plain
        == '⠦ run_code · 6m 37s · shell pytest b · b line 1 · 1 line'
    )
    tracker.observe(SandboxCallFinishedEvent(result=ToolReturnPart('shell', 'ok', tool_call_id='rc1__8')))
    assert (
        Text.from_ansi(tracker.format_foreground_row('rc1', 'run_code', glyph='⠦', elapsed=397.0, now=now[0])).plain
        == '⠦ run_code · 6m 37s · shell pytest a · a line 2 · 2 lines'
    )
    tracker.observe(SandboxCallFinishedEvent(result=ToolReturnPart('shell', 'ok', tool_call_id='rc1__7')))

    # A top-level provider-assigned call ID containing `__` attaches directly to that call, not a synthetic parent.
    tracker.observe(FunctionToolCallEvent(part=ToolCallPart('shell', {}, tool_call_id='prov__top')))
    tracker.observe(CommandStartedEvent(tool_call_id='prov__top', command='make build', pid=200))
    tracker.observe(CommandOutputEvent(tool_call_id='prov__top', text='compiling\n'))
    assert (
        Text.from_ansi(tracker.format_foreground_row('prov__top', 'shell', glyph='⠦', elapsed=4.0, now=now[0])).plain
        == '⠦ shell make build · 4s · compiling · 1 line'
    )
    tracker.observe(FunctionToolResultEvent(part=ToolReturnPart('shell', 'ok', tool_call_id='prov__top')))

    # Standalone `CommandStartedEvent` without prior `FunctionToolCallEvent` creates a direct entry.
    tracker.observe(CommandStartedEvent(tool_call_id='direct_sh', command='echo direct', pid=201))
    assert (
        Text.from_ansi(tracker.format_foreground_row('direct_sh', 'shell', glyph='⠦', elapsed=2.0, now=now[0])).plain
        == '⠦ shell echo direct · 2s'
    )
    tracker.observe(FunctionToolResultEvent(part=ToolReturnPart('shell', 'ok', tool_call_id='direct_sh')))

    # `tool_call_id=None` shell events attach to the sole active call, and unknown explicit IDs do not bleed across calls.
    tracker.observe(FunctionToolResultEvent(part=ToolReturnPart('run_code', 'ok', tool_call_id='rc1')))
    tracker.observe(CommandStartedEvent(tool_call_id=None, command='ignored', pid=1))
    tracker.observe(CommandOutputEvent(tool_call_id=None, text='ignored\n'))
    tracker.observe(CommandOutputEvent(tool_call_id='unknown', text='ignored\n'))
    tracker.observe(
        CommandFinishedEvent(
            tool_call_id=None, pid=1, exit_code=0, output_path='/tmp/o', status_path='/tmp/s', truncated=False
        )
    )
    tracker.observe(FunctionToolCallEvent(part=ToolCallPart('custom_exec', {}, tool_call_id='solo')))
    tracker.observe(CommandStartedEvent(tool_call_id=None, command='   \n  ', pid=2))
    tracker.observe(CommandOutputEvent(tool_call_id=None, text='only active shell\n'))
    assert (
        Text.from_ansi(tracker.format_foreground_row('solo', 'custom_exec', glyph='⠦', elapsed=2.0, now=now[0])).plain
        == '⠦ custom_exec · 2s · only active shell · 1 line'
    )
    tracker.clear()
    assert (
        Text.from_ansi(tracker.format_foreground_row('solo', 'custom_exec', glyph='⠦', elapsed=2.0, now=now[0])).plain
        == '⠦ custom_exec · 2s'
    )


async def test_pending_approval_shows_no_row_and_elapsed_starts_at_readiness() -> None:
    """Calls waiting for approval are not in `RunningCalls.live()`, so no panel row appears and wait time is excluded."""
    now = [100.0]
    calls = RunningCalls()
    ui, _ = tasks_with(calls, clock=lambda: now[0])

    # `FunctionToolCallEvent` fires before approval checks: even after 10s of approval wait, `Tasks.rows` stays empty.
    ui.tool_activity.observe(
        FunctionToolCallEvent(part=ToolCallPart('shell', {'command': 'rm -rf build'}, tool_call_id='c_approve'))
    )
    now[0] = 110.0
    assert ui.rows('⠦') == ()

    # Once approved and ready in `RunningCalls.live()`, elapsed counts from readiness (t=110), not t=100.
    async with live_tools(('c_approve', 'shell'), calls=calls):
        assert ui.rows('⠦') == ()
        now[0] = 110.0 + TOOL_HINT_DELAY + 2.5
        rows = _plain(ui.rows('⠦'))
        assert rows == ['⠦ shell rm -rf build · 4s · Ctrl+B background']


async def test_session_runtime_renders_unified_foreground_row_and_transitions_on_ctrl_b(tmp_path: Path) -> None:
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
    assert runtime.tasks.calls is not None
    runtime.session.running_calls = lambda: runtime.tasks.calls
    now = [0.0]
    runtime.tasks.clock = lambda: now[0]
    observed_output = asyncio.Event()
    original_observe = runtime.tasks.tool_activity.observe

    def track_observe(event: AgentStreamEvent) -> None:
        original_observe(event)
        if isinstance(event, CommandOutputEvent):
            observed_output.set()

    setattr(runtime.tasks.tool_activity, 'observe', track_observe)

    async with runtime.process, agent:
        turn_task = asyncio.create_task(runtime.run_turn(TurnStart(text='check')))
        await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await asyncio.wait_for(observed_output.wait(), timeout=READINESS_WAIT_TIMEOUT)

        # First paint records readiness at t=0; after 3.5s, `Tasks.rows` shows ONE unified row with tail & Ctrl+B hint.
        assert runtime.tasks.rows('⠦') == ()
        now[0] = TOOL_HINT_DELAY + 2.0
        rows = _plain(runtime.tasks.rows('⠦'))
        assert rows == ['⠦ shell make check · 3s · Ctrl+B background · running suite · 1 line']

        # Ctrl+B moves the call to the background: the foreground row disappears and becomes a single background row.
        assert runtime.tasks.promote() == 'Moved `shell` to background.'
        bg_rows = _plain(runtime.tasks.rows('⠦'))
        assert len(bg_rows) == 1 and 'background' in bg_rows[0] and 'Ctrl+B' not in bg_rows[0]

        release.set()
        outcome = await asyncio.wait_for(turn_task, timeout=READINESS_WAIT_TIMEOUT)
        assert outcome.outcome == 'completed', outcome.error
        await runtime.tasks.aclose_tools()
        assert runtime.tasks.rows('⠦') == ()

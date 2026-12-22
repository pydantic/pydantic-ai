"""Ctrl+B backgrounded tool calls stay visually distinct in the transcript and report completion.

Not VCR tests: they drive Pax's transcript renderers and `SessionRuntime` offline with `FunctionModel`.
"""

import asyncio
import io
from collections.abc import AsyncIterable, AsyncIterator
from pathlib import Path
from typing import Literal

import anyio
import anyio.lowlevel
import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, AgentStreamEvent, FunctionToolset, ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    BinaryContent,
    EnqueuedMessagesEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolResultSource,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.background_tools import BackgroundToolResultPart
from pydantic_ai_harness.shell import CommandStartedEvent
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.tasks import Tasks
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering.compact_renderer import CompactStreamRenderer
from pydantic_ai_pax.ui.rendering.history import render_history
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer
from pydantic_ai_pax.ui.rendering.tool_output import BackgroundCompletionInfo
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.live_tools import live_tools


def _surface_console() -> tuple[PromptSurface, Console]:
    """A transcript surface and its console; under 3 rows tall, the bare-screen footer paints nothing into it."""
    surface = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    return surface, Console(file=surface, force_terminal=True, color_system='truecolor', width=100, height=2)


def _plain_rows(surface: PromptSurface, *, width: int = 100) -> list[str]:
    lines = [Text.from_ansi(row).plain for row in surface.transcript.frame(width=width, height=200).rows]
    return [line for line in lines if line.strip()]


@pytest.mark.parametrize('transcript', ['compact', 'full'])
async def test_backgrounded_shell_call_is_distinct_and_reports_completion(
    tmp_path: Path, transcript: Literal['compact', 'full']
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    mode = ['background']

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        has_bg_result = any(
            isinstance(part, BackgroundToolResultPart) or '<pyai:data kind="background_tools.tool_result"' in str(part)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        )
        if has_bg_result:
            if mode[0] == 'foreground':
                if any(
                    isinstance(part, ToolReturnPart) and part.content == 'fg-output\n'
                    for msg in messages
                    if isinstance(msg, ModelRequest)
                    for part in msg.parts
                ):
                    yield 'foreground-done'
                    return
                yield {0: DeltaToolCall(name='shell', json_args='{"command": "echo fg"}', tool_call_id='call_same')}
                return
            yield 'saw-background-completion'
            return
        if any(
            isinstance(part, ToolReturnPart) and 'running in background' in str(part.content)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        ):
            yield 'continuing-while-bg'
            return
        yield {0: DeltaToolCall(name='shell', json_args='{"command": "make test"}', tool_call_id='call_same')}

    class FakeShell(AbstractCapability[None]):
        def get_toolset(self) -> FunctionToolset[None]:
            toolset: FunctionToolset[None] = FunctionToolset()

            @toolset.tool
            async def shell(ctx: RunContext[None], command: str) -> str:
                await ctx.emit(CommandStartedEvent(tool_call_id=ctx.tool_call_id, command=command, pid=42))
                if mode[0] == 'foreground':
                    return 'fg-output\n'
                started.set()
                await release.wait()
                return 'passed 12 tests\n'

            return toolset

    agent = Agent(FunctionModel(stream_function=stream), deps_type=type(None), capabilities=[FakeShell()])

    surface, console = _surface_console()
    runtime = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=console,
        settings=Settings(model=None, permissions='full', transcript=transcript),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )
    assert runtime.tasks.calls is not None
    runtime.session.running_calls = lambda: runtime.tasks.calls
    now = [100.0]
    runtime.tasks.clock = lambda: now[0]

    async with runtime.process, agent:

        async def trigger_ctrl_b() -> str:
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            return runtime.tasks.promote()

        bg_task = asyncio.create_task(trigger_ctrl_b())
        outcome = await runtime.run_turn(TurnStart(text='run tests'))
        assert outcome.outcome == 'completed', outcome.error
        assert await asyncio.wait_for(bg_task, timeout=READINESS_WAIT_TIMEOUT) == 'Moved `shell` to background.'

        collapsed = _plain_rows(surface)
        if transcript == 'compact':
            assert '◐ Ran 1 command (make test) · in background · ctrl+o to expand' in collapsed
            assert '● Ran 1 command (make test)' not in '\n'.join(collapsed)
        else:
            assert '● shell make test' in collapsed
            assert '  ⎿ moved to background · /tasks to inspect' in collapsed

        # Expanding with Ctrl+O must show the background handoff, never the model-facing receipt text.
        surface.toggle_details()
        expanded_rows = _plain_rows(surface)
        assert 'Do not repeat or poll it' not in '\n'.join(expanded_rows)
        if transcript == 'compact':
            assert '  ⎿ moved to background · /tasks to inspect' in expanded_rows
        surface.toggle_details()

        # Finish the background call and run the automated wake-up turn.
        woken = asyncio.Event()
        # A finished detached call wakes the idle prompt loop, which reads `tasks.wake` first.
        runtime.tasks.wake = woken.set
        now[0] = 112.0
        release.set()
        await asyncio.wait_for(woken.wait(), timeout=READINESS_WAIT_TIMEOUT)

        completion_turn = await runtime.run_turn(TurnStart(text='', automated=True), automated=True)
        assert completion_turn.outcome == 'completed', completion_turn.error

        after = _plain_rows(surface)
        assert '● shell make test' in after
        assert '  ⎿ finished in background · 12s · ctrl+o to expand' in after
        assert after.index('  ⎿ finished in background · 12s · ctrl+o to expand') < after.index(
            'saw-background-completion'
        )

        # Ctrl+O expands the background completion's actual output.
        surface.toggle_details()
        expanded_after = _plain_rows(surface)
        assert '  ⎿ finished in background · 12s' in expanded_after
        assert '    passed 12 tests' in expanded_after
        surface.toggle_details()

        # Reusing the same `tool_call_id` for a later foreground call renders as a normal finished call.
        mode[0] = 'foreground'
        fg_outcome = await runtime.run_turn(TurnStart(text='run fg'))
        assert fg_outcome.outcome == 'completed', fg_outcome.error
        fg_rows = _plain_rows(surface)
        if transcript == 'compact':
            assert any('● Ran 1 command (echo fg)' in row for row in fg_rows)
            assert not any('echo fg' in row and 'in background' in row for row in fg_rows)
        else:
            # No second "moved to background" row for the foreground call.
            assert sum('moved to background' in row for row in fg_rows) == 1


@pytest.mark.parametrize('failure_mode', ['failed', 'cancelled'])
async def test_background_completion_reports_failed_and_cancelled_outcomes(
    tmp_path: Path, failure_mode: Literal['failed', 'cancelled']
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        if any(
            isinstance(part, BackgroundToolResultPart) or '<pyai:data kind="background_tools.tool_result"' in str(part)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        ):
            yield 'handled-outcome'
            return
        if any(
            isinstance(part, ToolReturnPart) and 'running in background' in str(part.content)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        ):
            yield 'turn-ended'
            return
        yield {0: DeltaToolCall(name='slow_check', json_args='{}', tool_call_id='call_fail')}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def slow_check() -> str:
        started.set()
        await release.wait()
        raise ModelRetry('check failed: 2 errors')

    surface, console = _surface_console()
    runtime = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=console,
        settings=Settings(model=None, permissions='full', transcript='compact'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )
    assert runtime.tasks.calls is not None
    runtime.session.running_calls = lambda: runtime.tasks.calls

    async with runtime.process, agent:

        async def trigger_ctrl_b() -> str:
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            return runtime.tasks.promote()

        bg_task = asyncio.create_task(trigger_ctrl_b())
        outcome = await runtime.run_turn(TurnStart(text='run check'))
        assert outcome.outcome == 'completed', outcome.error
        await asyncio.wait_for(bg_task, timeout=READINESS_WAIT_TIMEOUT)

        woken = asyncio.Event()
        # A finished detached call wakes the idle prompt loop, which reads `tasks.wake` first.
        runtime.tasks.wake = woken.set
        if failure_mode == 'cancelled':
            runtime.tasks.stop_tool('call_fail')
        else:
            release.set()
        await asyncio.wait_for(woken.wait(), timeout=READINESS_WAIT_TIMEOUT)

        completion_turn = await runtime.run_turn(TurnStart(text='', automated=True), automated=True)
        assert completion_turn.outcome == 'completed', completion_turn.error
        joined = '\n'.join(_plain_rows(surface))
        expected = 'cancelled in background' if failure_mode == 'cancelled' else 'failed in background'
        assert expected in joined


async def test_compact_partial_background_group_non_shell_expand_and_detailed_grep_and_grouped_handoff() -> None:
    """Partial background groups, evicted-call handoffs, detailed grep, and grouped mode all render handoffs cleanly."""
    surface, console = _surface_console()
    handoffs = {'c2', 'c3', 'evicted'}

    def consume(call_id: str) -> bool:
        if call_id in handoffs:
            handoffs.remove(call_id)
            return True
        return False

    renderer = CompactStreamRenderer(console, stop_loading=lambda: None, smooth=False, is_background_handoff=consume)
    await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('fetch', {'url': 'a'}, tool_call_id='c1')))
    await renderer.on_stream_event(FunctionToolResultEvent(part=ToolReturnPart('fetch', 'ok', tool_call_id='c1')))
    await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('fetch', {'url': 'b'}, tool_call_id='c2')))
    await renderer.on_stream_event(
        FunctionToolResultEvent(part=ToolReturnPart('fetch', 'running in background', tool_call_id='c2'))
    )
    # A result for an evicted/untracked call still consumes its handoff marker so reusing the ID later works normally.
    await renderer.on_stream_event(
        FunctionToolResultEvent(part=ToolReturnPart('fetch', 'running in background', tool_call_id='evicted'))
    )
    assert 'evicted' not in handoffs
    # Break block while c3 is still in-flight, then hand off c3 across the block boundary.
    await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('fetch', {'url': 'c'}, tool_call_id='c3')))
    await renderer.print_renderable(Text('divider'))
    await renderer.on_stream_event(
        FunctionToolResultEvent(part=ToolReturnPart('fetch', 'running in background', tool_call_id='c3'))
    )
    await renderer.finish()

    collapsed = '\n'.join(_plain_rows(surface))
    assert '◐ Called 3 tools (fetch, fetch, fetch) · 2 in background' in collapsed

    surface.toggle_details()
    expanded = '\n'.join(_plain_rows(surface))
    assert 'moved to background · /tasks to inspect' in expanded

    # Detailed mode shows the handoff row for `grep` whether `show_tool_output` is false or true, never `Results: grep`.
    for show_output in (False, True):
        out = io.StringIO()
        detailed = StreamRenderer(
            Console(file=out, force_terminal=False, width=100),
            stop_loading=lambda: None,
            show_tool_output=show_output,
            tool_calls='detailed',
            smooth=False,
            is_background_handoff=lambda cid: cid == 'g-grep',
        )
        await detailed.on_stream_event(
            FunctionToolCallEvent(
                part=ToolCallPart('grep', {'pattern': 'needle', 'path': 'src'}, tool_call_id='g-grep')
            )
        )
        await detailed.on_stream_event(
            FunctionToolResultEvent(part=ToolReturnPart('grep', 'running in background receipt', tool_call_id='g-grep'))
        )
        await detailed.finish()
        rendered = out.getvalue()
        assert 'moved to background · /tasks to inspect' in rendered
        assert 'Results: grep' not in rendered
        assert 'running in background receipt' not in rendered

    # Grouped mode closes the group and shows the handoff row instead of silently counting it as finished.
    grouped_out = io.StringIO()
    grouped_consumed: list[str] = []
    grouped = StreamRenderer(
        Console(file=grouped_out, force_terminal=False, width=100),
        stop_loading=lambda: None,
        tool_calls='grouped',
        smooth=False,
        is_background_handoff=lambda cid: grouped_consumed.append(cid) is None and True,
    )
    await grouped.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('fetch', {}, tool_call_id='g1')))
    await grouped.on_stream_event(FunctionToolResultEvent(part=ToolReturnPart('fetch', 'bg', tool_call_id='g1')))
    await grouped.finish()
    assert grouped_consumed == ['g1']
    assert 'moved to background · /tasks to inspect' in grouped_out.getvalue()


async def test_background_completion_handles_multimodal_content_and_fallback_metadata() -> None:
    """Completion rows handle sequence content, empty content, error/denied outcomes, and untracked fallback parts."""
    surface, console = _surface_console()
    infos = {
        'enq-err': BackgroundCompletionInfo(tool_name='run_job', preview='build', outcome='error', elapsed=12.0),
        'enq-denied': BackgroundCompletionInfo(tool_name='guard_tool', preview='deploy', outcome='ok', elapsed=3.0),
    }
    renderer = StreamRenderer(
        console,
        stop_loading=lambda: None,
        smooth=False,
        background_completion=infos.get,
    )

    err_part = BackgroundToolResultPart(
        tool_name='run_job',
        tool_call_id='c-err',
        content=['line one', TextContent('line two'), BinaryContent(data=b'x', media_type='image/png')],
        outcome='failed',
        source=ToolResultSource(tool_name='run_job', tool_call_id='c-err'),
    )
    tracked_denied = BackgroundToolResultPart(
        tool_name='guard_tool',
        tool_call_id='c-td',
        content='blocked by policy',
        outcome='denied',
        source=ToolResultSource(tool_name='guard_tool', tool_call_id='c-td'),
    )
    fallback_ok = BackgroundToolResultPart(
        tool_name='plain_tool',
        tool_call_id='c-fb-ok',
        content='',
        outcome=None,
        source=ToolResultSource(tool_name='plain_tool', tool_call_id='c-fb-ok'),
    )
    fallback_failed = BackgroundToolResultPart(
        tool_name='broken_tool',
        tool_call_id='c-fb-fail',
        content='boom',
        outcome='failed',
        source=ToolResultSource(tool_name='broken_tool', tool_call_id='c-fb-fail'),
    )
    fallback_denied = BackgroundToolResultPart(
        tool_name='denied_tool',
        tool_call_id='c-fb-denied',
        content='not allowed',
        outcome='denied',
        source=ToolResultSource(tool_name='denied_tool', tool_call_id='c-fb-denied'),
    )
    await renderer.on_stream_event(
        EnqueuedMessagesEvent(enqueue_id='enq-err', messages=(ModelRequest(parts=[err_part]),))
    )
    await renderer.on_stream_event(
        EnqueuedMessagesEvent(enqueue_id='enq-denied', messages=(ModelRequest(parts=[tracked_denied]),))
    )
    await renderer.on_stream_event(
        EnqueuedMessagesEvent(enqueue_id='enq-fb-ok', messages=(ModelRequest(parts=[fallback_ok]),))
    )
    await renderer.on_stream_event(
        EnqueuedMessagesEvent(enqueue_id='enq-fb-fail', messages=(ModelRequest(parts=[fallback_failed]),))
    )
    await renderer.on_stream_event(
        EnqueuedMessagesEvent(enqueue_id='enq-fb-denied', messages=(ModelRequest(parts=[fallback_denied]),))
    )
    await renderer.finish()

    assert _plain_rows(surface) == [
        '● run_job build',
        '  ⎿ error in background · 12s · ctrl+o to expand',
        '● guard_tool deploy',
        '  ⎿ failed in background · 3s · ctrl+o to expand',
        '● plain_tool',
        '  ⎿ finished in background',
        '● broken_tool',
        '  ⎿ failed in background · ctrl+o to expand',
        '● denied_tool',
        '  ⎿ failed in background · ctrl+o to expand',
    ]

    surface.toggle_details()
    assert _plain_rows(surface) == [
        '● run_job build',
        '  ⎿ error in background · 12s',
        '    line one',
        '    line two',
        '● guard_tool deploy',
        '  ⎿ failed in background · 3s',
        '    blocked by policy',
        '● plain_tool',
        '  ⎿ finished in background',
        '● broken_tool',
        '  ⎿ failed in background',
        '    boom',
        '● denied_tool',
        '  ⎿ failed in background',
        '    not allowed',
    ]


async def test_tasks_preview_and_handoff_public_api() -> None:
    """`Tasks` refreshes/clears previews, preserves command overrides, clears turn tracking, and clears per conversation."""
    now = [50.0]
    ui = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: 'root',
        directory=None,
        detach_tools=True,
        clock=lambda: now[0],
    )
    assert ui.calls is not None
    ui.note_tool_call(CommandStartedEvent(tool_call_id='c-blank', command='   \n  ', pid=1))
    assert ui.consume_background_handoff('missing') is False
    assert ui.consume_completion_info('missing') is None

    # Reusing a `tool_call_id` with no string preview clears the prior preview; `grep` and `read_file` reuse header helpers.
    ui.note_tool_call(FunctionToolCallEvent(part=ToolCallPart('read_file', {'path': 'old.py'}, tool_call_id='c-clear')))
    ui.note_tool_call(FunctionToolCallEvent(part=ToolCallPart('other', {'count': 3}, tool_call_id='c-clear')))
    ui.note_tool_call(
        FunctionToolCallEvent(part=ToolCallPart('grep', {'pattern': 'needle', 'path': 'src'}, tool_call_id='c-grep'))
    )
    async with live_tools(('c-clear', 'other'), ('c-grep', 'grep'), calls=ui.calls) as (_, release):
        assert ui.background_all(ui.background_candidates())
        assert {record.call_id: record.preview for record in ui.tool_records()} == {
            'c-clear': '',
            'c-grep': "'needle' in 'src'",
        }
        release.set()
    # `clear_turn_tracking` drops unconsumed handoff markers and previews when a turn ends without consuming them.
    ui.clear_turn_tracking()
    assert ui.consume_background_handoff('c-clear') is False

    # `CommandStartedEvent` overrides the preview for a shell call, and `FunctionToolCallEvent` refreshes reused IDs.
    ui.note_tool_call(FunctionToolCallEvent(part=ToolCallPart('shell', {'command': 'old'}, tool_call_id='c-shell')))
    ui.note_tool_call(CommandStartedEvent(tool_call_id='c-shell', command='echo hi', pid=2))
    async with live_tools(('c-shell', 'shell'), calls=ui.calls) as (_, release):
        ui.rows('*')
        now[0] = 65.0
        assert ui.promote() == 'Moved `shell` to background.'
        assert [record.preview for record in ui.tool_records() if record.call_id == 'c-shell'] == ['echo hi']
        assert ui.consume_background_handoff('c-shell') is True
        assert ui.consume_background_handoff('c-shell') is False
        now[0] = 95.0
        release.set()

    # Completed detached calls wait for delivery; clearing another conversation leaves them, clearing `'root'` drops them.
    assert ui.waiting('root') is True
    await ui.clear_tools(conversation_id='other')
    assert ui.waiting('root') is True
    await ui.clear_tools(conversation_id='root')
    assert ui.waiting('root') is False
    await ui.aclose_tools()


async def test_a_turn_end_drops_completions_no_renderer_took() -> None:
    """A completion delivered into a run whose events nothing renders is dropped once the turn ends."""
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None, detach_tools=True)
    assert ui.calls is not None
    async with live_tools(('c-done', 'slow'), calls=ui.calls, background=True) as (_, release):
        release.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while ui.calls.live(conversation_id='root'):
                await anyio.lowlevel.checkpoint()
    assert ui.waiting('root')

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'ok'

    enqueued: list[str] = []

    async def collect(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        enqueued.extend([event.enqueue_id async for event in events if isinstance(event, EnqueuedMessagesEvent)])

    agent = Agent(FunctionModel(stream_function=reply), capabilities=[ui.tool_reports()])
    await agent.run('hi', conversation_id='root', event_stream_handler=collect)
    [enqueue_id] = enqueued
    assert not ui.waiting('root')
    ui.clear_turn_tracking()
    assert ui.consume_completion_info(enqueue_id) is None
    await ui.aclose_tools()


@pytest.mark.parametrize('transcript', ['compact', 'full'])
async def test_resumed_history_replays_background_handoff_and_completion(
    transcript: Literal['compact', 'full'],
) -> None:
    """A restored conversation shows a backgrounded call's receipt as a handoff and its saved result as a completion row."""
    surface, console = _surface_console()
    renderer_cls = CompactStreamRenderer if transcript == 'compact' else StreamRenderer
    renderer = renderer_cls(console, stop_loading=lambda: None, smooth=False)
    source = ToolResultSource(tool_name='shell', tool_call_id='c1')
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('run tests')], run_id='a'),
        ModelResponse(parts=[ToolCallPart('read_file', {'path': 'a.py'}, tool_call_id='c1')], run_id='a'),
        ModelRequest(parts=[ToolReturnPart('read_file', 'contents', tool_call_id='c1')], run_id='a'),
        ModelResponse(parts=[ToolCallPart('shell', {'command': 'make missing'}, tool_call_id='c1')], run_id='a'),
        ModelRequest(parts=[ToolReturnPart('shell', 'no such file', tool_call_id='c1', outcome='failed')], run_id='a'),
        ModelResponse(parts=[ToolCallPart('shell', {'command': 'make test'}, tool_call_id='c1')], run_id='a'),
        ModelRequest(parts=[ToolReturnPart('shell', 'running in background', tool_call_id='c1')], run_id='a'),
        ModelResponse(parts=[ToolCallPart('shell', {'command': 'echo again'}, tool_call_id='c1')], run_id='a'),
        ModelRequest(parts=[ToolReturnPart('shell', 'again', tool_call_id='c1')], run_id='a'),
        ModelResponse(parts=[TextPart('continuing')], run_id='a'),
        ModelRequest(
            parts=[
                BackgroundToolResultPart(tool_name='shell', tool_call_id='c1', content='passed', source=source),
                BackgroundToolResultPart(tool_name='shell', tool_call_id='c9', content='orphan', source=source),
            ],
            run_id='b',
        ),
        ModelResponse(parts=[ToolCallPart('shell', {'command': 'echo fg'}, tool_call_id='c1')], run_id='b'),
        ModelRequest(parts=[ToolReturnPart('shell', 'fg', tool_call_id='c1')], run_id='b'),
        ModelResponse(parts=[TextPart('done')], run_id='b'),
    ]
    await render_history(messages, console=console, renderer=renderer)

    if transcript == 'compact':
        surface.toggle_details()
    joined = '\n'.join(_plain_rows(surface))
    handoff = joined.index('moved to background · /tasks to inspect')
    assert joined.count('moved to background · /tasks to inspect') == 1
    assert joined.index('make test') < handoff < joined.index('echo again')
    assert joined.count('finished in background') == 2
    assert 'no such file' in joined

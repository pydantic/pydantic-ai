"""Ctrl+B backgrounded tool calls stay visually distinct in the transcript and report completion.

Not VCR tests: they drive Pax's transcript renderers and `SessionRuntime` offline with `FunctionModel`.
"""

import asyncio
import io
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, FunctionToolset, ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    BinaryContent,
    EnqueuedMessagesEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    TextContent,
    ToolCallPart,
    ToolResultSource,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.background_tools import BackgroundCallCompletion, BackgroundToolResultPart
from pydantic_ai_harness.shell import CommandStartedEvent
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.tasks import Tasks
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering.compact_renderer import CompactStreamRenderer
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer
from pydantic_ai_pax.ui.rendering.tool_output import BackgroundCompletionInfo
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.live_tools import live_tools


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

    surface = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=100)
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

    async with runtime.process, agent:

        async def trigger_ctrl_b() -> str:
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            return runtime.tasks.promote()

        bg_task = asyncio.create_task(trigger_ctrl_b())
        outcome = await runtime.run_turn(TurnStart(text='run tests'))
        assert outcome.outcome == 'completed', outcome.error
        assert await asyncio.wait_for(bg_task, timeout=READINESS_WAIT_TIMEOUT) == 'Moved `shell` to background.'

        collapsed = _plain_rows(surface)
        joined = '\n'.join(collapsed)
        if transcript == 'compact':
            assert '◐' in joined and 'in background' in joined
            assert '● Ran 1 command (make test)' not in joined
        else:
            assert 'moved to background · /tasks to inspect' in joined

        # Expanding with Ctrl+O must show the background handoff, never the model-facing receipt text.
        surface.toggle_details()
        expanded = '\n'.join(_plain_rows(surface))
        assert 'Do not repeat or poll it' not in expanded
        if transcript == 'compact':
            assert 'moved to background · /tasks to inspect' in expanded
        surface.toggle_details()

        # Finish the background call and run the automated wake-up turn.
        woken = asyncio.Event()
        original_wake = runtime.wake

        def on_wake() -> None:
            woken.set()
            original_wake()

        runtime.wake = on_wake  # type: ignore[method-assign]
        release.set()
        await asyncio.wait_for(woken.wait(), timeout=READINESS_WAIT_TIMEOUT)

        completion_turn = await runtime.run_turn(TurnStart(text='', automated=True), automated=True)
        assert completion_turn.outcome == 'completed', completion_turn.error

        after = _plain_rows(surface)
        after_joined = '\n'.join(after)
        assert 'finished in background' in after_joined
        assert 'make test' in after_joined
        assert after_joined.index('finished in background') < after_joined.index('saw-background-completion')

        # Ctrl+O expands the background completion's actual output.
        surface.toggle_details()
        expanded_after = '\n'.join(_plain_rows(surface))
        assert 'passed 12 tests' in expanded_after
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

    surface = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=100)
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
        original_wake = runtime.wake

        def on_wake() -> None:
            woken.set()
            original_wake()

        runtime.wake = on_wake  # type: ignore[method-assign]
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
    surface = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=100)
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
    """Completion rows handle sequence content, empty content, error outcome, and untracked ok/failed fallback parts."""
    surface = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=100)
    infos = {
        'enq-err': BackgroundCompletionInfo(tool_name='run_job', preview='build', outcome='error', elapsed=12.0),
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
    await renderer.on_stream_event(
        EnqueuedMessagesEvent(enqueue_id='enq-err', messages=(ModelRequest(parts=[err_part]),))
    )
    await renderer.on_stream_event(
        EnqueuedMessagesEvent(enqueue_id='enq-fb-ok', messages=(ModelRequest(parts=[fallback_ok]),))
    )
    await renderer.on_stream_event(
        EnqueuedMessagesEvent(enqueue_id='enq-fb-fail', messages=(ModelRequest(parts=[fallback_failed]),))
    )
    await renderer.finish()

    collapsed = '\n'.join(_plain_rows(surface))
    assert 'run_job build' in collapsed
    assert 'error in background · 12s' in collapsed
    assert 'plain_tool' in collapsed
    assert 'finished in background' in collapsed
    assert 'broken_tool' in collapsed
    assert 'failed in background' in collapsed

    surface.toggle_details()
    expanded = '\n'.join(_plain_rows(surface))
    assert 'line one' in expanded and 'line two' in expanded


async def test_tasks_preview_handoff_and_completion_queue_cleanup() -> None:
    """`Tasks` refreshes reused-ID previews, queues multiple handoffs, requeues unacknowledged items, and clears per conversation."""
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
    ui.note_tool_call(FunctionToolCallEvent(part=ToolCallPart('read_file', {'path': 'old.py'}, tool_call_id='c-reuse')))
    # Reusing a `tool_call_id` refreshes the preview (and clears it when empty), while `CommandStartedEvent` overrides.
    ui.note_tool_call(FunctionToolCallEvent(part=ToolCallPart('other', {'count': 3}, tool_call_id='c-reuse')))
    ui.note_tool_call(FunctionToolCallEvent(part=ToolCallPart('grep', {'pattern': 'fresh'}, tool_call_id='c-reuse')))
    ui.note_tool_call(CommandStartedEvent(tool_call_id='c-shell', command='echo hi', pid=2))
    assert ui.consume_background_handoff('missing') is False
    assert ui.consume_completion_info('missing') is None

    # Backgrounding captures the refreshed preview and total elapsed time; two handoffs for one ID drain in FIFO order.
    async with live_tools(('c-reuse', 'grep'), calls=ui.calls) as (_, release):
        ui.rows('*')
        now[0] = 65.0
        assert ui.promote() == 'Moved `grep` to background.'
        # Simulate a second queued handoff for the same call_id to cover non-empty remaining queue branch.
        ui._pending_handoffs['c-reuse'].append(object())  # pyright: ignore[reportPrivateUsage]
        assert ui.consume_background_handoff('c-reuse') is True
        assert ui.consume_background_handoff('c-reuse') is True
        assert ui.consume_background_handoff('c-reuse') is False
        now[0] = 95.0
        release.set()

    part2 = BackgroundToolResultPart(
        tool_name='read_file',
        tool_call_id='c-read',
        content='done',
        source=ToolResultSource(tool_name='read_file', tool_call_id='c-read'),
    )
    comp2 = BackgroundCallCompletion(
        call_id='c-read', tool_name='read_file', run_id='r1', conversation_id='root', outcome='ok', part=part2
    )
    ui._tool_queue.record(comp2)  # pyright: ignore[reportPrivateUsage]

    # Acknowledge comp1 (leaving comp2 unacknowledged so `receiving` exit requeues comp2).
    delivered_ids = iter(['enq-1', 'enq-2'])
    with ui._tool_queue.receiving(  # pyright: ignore[reportPrivateUsage]
        conversation_id='root',
        deliver=lambda _p, _prio: next(delivered_ids),
        dequeue=lambda _eid: True,
    ):
        info1 = ui.consume_completion_info('enq-1')
        assert info1 is not None
        assert info1.tool_name == 'grep'
        assert info1.preview == 'fresh'
        assert info1.outcome == 'ok'
        assert info1.elapsed == pytest.approx(45.0)
        ui._tool_queue.acknowledge('enq-1')  # pyright: ignore[reportPrivateUsage]

    # Unacknowledged comp2 was requeued and is redelivered in the next `receiving` block.
    assert ui.waiting('root') is True
    redelivered: list[BackgroundToolResultPart] = []
    with ui._tool_queue.receiving(  # pyright: ignore[reportPrivateUsage]
        conversation_id='root',
        deliver=lambda p, _prio: redelivered.append(p) is None and 'enq-3' or 'enq-3',
        dequeue=lambda _eid: True,
    ):
        assert len(redelivered) == 1 and redelivered[0].tool_call_id == 'c-read'
        ui._tool_queue.acknowledge('enq-3')  # pyright: ignore[reportPrivateUsage]

    # Clearing another conversation leaves `'enq-3'` intact; clearing `'root'` drops it.
    await ui.clear_tools(conversation_id='other')
    assert ui._tool_queue._delivered.get('enq-3') is not None  # pyright: ignore[reportPrivateUsage]
    await ui.clear_tools(conversation_id='root')
    assert ui.consume_completion_info('enq-3') is None
    await ui.aclose_tools()

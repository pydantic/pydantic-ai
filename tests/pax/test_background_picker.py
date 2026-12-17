"""Ctrl+B tool backgrounding, mixed task/tool picker, and interactive-only `BackgroundTools` wiring."""

import asyncio
import io
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from pathlib import Path
from typing import Literal

import anyio.lowlevel
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from termflow.tui.keys import Key
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, FunctionToolset, ModelRetry, ToolAnnotations
from pydantic_ai.capabilities import Capability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolResultSource,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, RunContext, ToolDefinition
from pydantic_ai_harness.background_tools import (
    BackgroundCallCompletion,
    BackgroundToolResultPart,
    BackgroundTools,
    RunningCall,
    RunningCalls,
)
from pydantic_ai_harness.sub_agents import DelegationTask, SubAgents
from pydantic_ai_pax.app import create_stock_agent, open_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, TurnStart, prepare_plugin
from pydantic_ai_pax.runtime.session import agent_capabilities
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.tasks import (
    TOOL_HINT_DELAY,
    BackgroundCandidate,
    BackgroundToolRecord,
    PickerRequest,
    Tasks,
)
from pydantic_ai_pax.ui.menus.background_picker import BACKGROUND_ALL, build_background_menu, open_background_picker
from pydantic_ai_pax.ui.menus.task_view import inspector_rows, open_tasks
from pydantic_ai_pax.ui.rendering import theme
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.menu_script import Script, pick
from tests.pax.surface_terminal import SurfaceTerminal
from tests.pax.test_tasks import task


def _feed(monkeypatch: pytest.MonkeyPatch, *keys: str) -> io.StringIO:
    remaining: Iterator[str] = iter(keys)
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.background_picker.menu_key', lambda: next(remaining, Key.ESCAPE))
    output = io.StringIO()
    monkeypatch.setattr('sys.stdout', output)
    monkeypatch.setenv('COLUMNS', '120')
    monkeypatch.setenv('LINES', '30')
    return output


class _StubCalls(RunningCalls):
    """Controllable `RunningCalls` for testing `Tasks` and the picker without spinning up a full run."""

    def __init__(
        self,
        entries: list[tuple[str, str, bool]] | None = None,
        *,
        accept: bool = True,
        invocations: dict[int, object] | None = None,
    ) -> None:
        super().__init__()
        self.entries: list[tuple[str, str, bool]] = list(entries or [])
        self.invocations: dict[int, object] = dict(invocations or {})
        self.accept = accept
        self.requested: list[str] = []

    def live(self, *, conversation_id: str | None = None) -> tuple[RunningCall, ...]:
        return tuple(
            RunningCall(cid, name, bg, invocation=self.invocations.get(idx))
            for idx, (cid, name, bg) in enumerate(self.entries)
        )

    def background(self, call: RunningCall) -> bool:
        self.requested.append(call.call_id)
        if not self.accept:
            return False
        for idx, (cid, name, bg) in enumerate(self.entries):
            if cid == call.call_id and not bg:
                self.entries[idx] = (cid, name, True)
                return True
        return False


def _tasks_with(
    calls: RunningCalls | None = None,
    *,
    request_picker: bool | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[Tasks, list[bool]]:
    picker_calls: list[bool] = []

    def req() -> PickerRequest:
        picker_calls.append(True)
        return 'opened' if request_picker else 'unavailable'

    ui = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: 'root',
        directory=None,
        calls=calls,
        clock=clock if clock is not None else (lambda: 0.0),
        request_picker=None if request_picker is None else req,
    )
    return ui, picker_calls


async def test_coder_plugin_and_open_stock_agent_do_not_bind_background_tools(tmp_path: Path) -> None:
    # `CoderPlugin` never binds `BackgroundTools` onto `StockAgent` (Pax attaches it per interactive run instead).
    standalone_host = PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={'repo_context': False},
        wake=lambda: True,
        can_wake=lambda: True,
    )
    loaded = await prepare_plugin(CoderPlugin, standalone_host)
    assert not any(isinstance(cap, BackgroundTools) for cap in loaded.capabilities)

    # `open_stock_agent` (used by programmatic callers and `pax acp`): no `BackgroundTools`.
    async with open_stock_agent(workspace=tmp_path) as stock_agent:
        caps = agent_capabilities(stock_agent) or ()
        assert not any(isinstance(cap, BackgroundTools) for cap in caps)


def test_promote_single_tool_and_delegate_exclusion() -> None:
    calls = _StubCalls([('c1', 'run_command', False), ('d1', 'delegate_task', False)])
    ui, picker_calls = _tasks_with(calls, request_picker=True)

    # `delegate_task` is ignored by `_foreground_tools`, so only `run_command` counts -> direct background, no picker.
    assert ui.promote() == 'Moved `run_command` to background.'
    assert calls.requested == ['c1']
    assert picker_calls == []

    # Pressing Ctrl+B again once already backgrounded finds nothing left in foreground.
    assert ui.promote() == 'No foreground tasks. /tasks opens the task inspector.'

    # A single foreground tool that raced with completion reports that tool already finished (with control bytes escaped).
    raced_calls = _StubCalls([('c2', 'run_\x1b[31mcommand', False)], accept=False)
    ui_raced, _ = _tasks_with(raced_calls)
    assert ui_raced.promote() == r'`run_\x1b[31mcommand` already finished.'

    # Non-backgroundable foreground task + single foreground tool -> backgrounds that single tool directly.
    calls3 = _StubCalls([('c3', 'run_command', False)])
    ui3, picker_calls3 = _tasks_with(calls3, request_picker=True)
    record = task()
    record.backgroundable = False
    ui3.owner.records[record.id] = record
    assert ui3.promote() == 'Moved `run_command` to background.'
    assert picker_calls3 == []


async def test_promote_multiple_items_requests_picker_or_backgrounds_all() -> None:
    # Two foreground tools with `request_picker` -> opens picker (returns empty notice synchronously).
    calls = _StubCalls([('c1', 'run_command', False), ('c2', 'run_code', False)])
    ui, picker_calls = _tasks_with(calls, request_picker=True)
    assert ui.promote() == ''
    assert picker_calls == [True]
    assert calls.requested == []

    # Without `request_picker`, falls back to backgrounding all eligible tools.
    ui_no_picker, _ = _tasks_with(calls, request_picker=None)
    assert ui_no_picker.promote() == 'Moved `run_command`, `run_code` to background.'
    assert calls.requested == ['c1', 'c2']

    # Mixed foreground task + foreground tool without picker backgrounds both.
    mixed_calls = _StubCalls([('c1', 'run_command', False)])
    ui_mixed, _ = _tasks_with(mixed_calls, request_picker=False)
    started = asyncio.Event()

    async def child(record: DelegationTask) -> str:
        started.set()
        await asyncio.Event().wait()
        return 'unreachable'  # pragma: no cover

    async with ui_mixed.owner.opened():
        pending = asyncio.create_task(
            ui_mixed.owner.delegate(
                agent_name='worker',
                prompt='inspect logs',
                conversation_id='root',
                model=None,
                background=False,
                resume=None,
                run=child,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert ui_mixed.promote() == 'Moved 1 task(s) and 1 tool(s) to background. /tasks to inspect.'
        assert 'not a result' in await pending


def test_panel_rows_and_hint_for_foreground_and_backgrounded_tools() -> None:
    now = [0.0]
    calls = _StubCalls([('call1234abcd', 'run_command', False)])
    ui, _ = _tasks_with(calls, clock=lambda: now[0])

    with theme.use(lambda: 'default'):
        # First observation records first-seen timestamp; advancing past `TOOL_HINT_DELAY` shows the hint.
        assert ui.rows('*') == ()
        now[0] += TOOL_HINT_DELAY

        # Single foreground tool, no tasks: shows Ctrl+B hint naming the tool.
        rows = ui.rows('*')
        assert len(rows) == 1
        assert 'Ctrl+B' in rows[0] and 'run_command' in rows[0]
        assert '/tasks' not in rows[0]

        # Two foreground tools, no tasks: shows generic Ctrl+B hint once both pass the delay.
        calls.entries.append(('call5678efgh', 'run_code', False))
        ui.rows('*')
        now[0] += TOOL_HINT_DELAY
        rows2 = ui.rows('*')
        assert len(rows2) == 1
        assert 'Ctrl+B' in rows2[0] and 'background' in rows2[0]
        assert 'run_command' not in rows2[0]

        # Backgrounded tool shows a status row; when no foreground work remains, Ctrl+B hint disappears.
        calls.entries = [('call1234abcd', 'run_command', True)]
        rows_bg = ui.rows('*')
        assert len(rows_bg) == 1
        assert 'run_command' in rows_bg[0] and 'call1234' in rows_bg[0] and 'background' in rows_bg[0]
        assert 'Ctrl+B' not in rows_bg[0]

        # Background delegated task + foreground tool: `/tasks inspect · Ctrl+B background`.
        record = task()
        record.background = True
        ui.owner.records[record.id] = record
        calls.entries = [('call1234abcd', 'run_command', False)]
        ui.rows('*')
        now[0] += TOOL_HINT_DELAY
        rows_mixed = ui.rows('*')
        assert '/tasks' in rows_mixed[-1] and 'Ctrl+B' in rows_mixed[-1]


def test_panel_hint_waits_for_delay_threshold_without_blocking_ctrl_b() -> None:
    """The live panel tracks first-seen per invocation using Pax's clock while Ctrl+B stays immediate."""
    now = [100.0]
    inv_1, inv_2 = object(), object()
    calls = _StubCalls([('call_fast_1', 'run_command', False)], invocations={0: inv_1})
    ui, _ = _tasks_with(calls, clock=lambda: now[0])

    with theme.use(lambda: 'default'):
        # Under `TOOL_HINT_DELAY` (1.5s): no hint row appears, preventing flicker for quick tools.
        assert ui.rows('*') == ()
        now[0] = 100.0 + TOOL_HINT_DELAY - 0.1
        assert ui.rows('*') == ()

        # Even with a background delegated task present, the Ctrl+B hint stays hidden until the threshold passes.
        bg_task = task()
        bg_task.background = True
        ui.owner.records[bg_task.id] = bg_task
        assert 'Ctrl+B' not in ui.rows('*')[-1]

        # At `TOOL_HINT_DELAY`: hint appears both alongside tasks and standalone.
        now[0] = 100.0 + TOOL_HINT_DELAY
        assert 'Ctrl+B' in ui.rows('*')[-1]
        ui.owner.records.clear()
        standalone_rows = ui.rows('*')
        assert len(standalone_rows) == 1
        assert 'Ctrl+B' in standalone_rows[0] and 'run_command' in standalone_rows[0]

        # A new invocation reusing the same `call_id` starts a fresh delay timer after the old invocation clears.
        calls.entries = [('call_fast_1', 'run_command', False)]
        calls.invocations = {0: inv_2}
        now[0] = 200.0
        assert ui.rows('*') == ()
        # Pressing Ctrl+B itself works immediately even before `TOOL_HINT_DELAY` elapses.
        assert ui.promote() == 'Moved `run_command` to background.'
        assert calls.requested == ['call_fast_1']


async def test_background_picker_menu_and_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _StubCalls([('c1111111', 'run_command', False), ('c2222222', 'run_code', False)])
    ui, _ = _tasks_with(calls)

    # Empty candidates -> notice without opening a menu.
    empty_ui, _ = _tasks_with(_StubCalls([]))
    assert await open_background_picker(empty_ui) == 'No foreground tasks. /tasks opens the task inspector.'

    # Single candidate left -> backgrounds directly without opening menu.
    single_ui, _ = _tasks_with(_StubCalls([('solo1234', 'run_command', False)]))
    assert await open_background_picker(single_ui) == 'Moved `run_command` to background.'

    # Render menu with mixed task + tool candidates and preview.
    started = asyncio.Event()

    async def child(record: DelegationTask) -> str:
        started.set()
        await asyncio.Event().wait()
        return 'unreachable'  # pragma: no cover

    async with ui.owner.opened():
        pending = asyncio.create_task(
            ui.owner.delegate(
                agent_name='worker',
                prompt='check tests',
                conversation_id='root',
                model=None,
                background=False,
                resume=None,
                run=child,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)

        # Also add a non-backgroundable task to verify it is excluded from candidates.
        non_bg = task(task_id='b' * 32)
        non_bg.backgroundable = False
        ui.owner.records[non_bg.id] = non_bg

        candidates = ui.background_candidates()
        assert [(c.kind, c.name) for c in candidates] == [
            ('task', 'worker'),
            ('tool', 'run_command'),
            ('tool', 'run_code'),
        ]

        # Paint and cancel with Esc (also navigate down to preview tool and "Background all").
        output = _feed(monkeypatch, Key.DOWN, Key.DOWN, Key.DOWN, Key.ESCAPE)
        assert build_background_menu(candidates).run().cancelled
        painted = output.getvalue()
        assert 'Task: worker' in painted
        assert 'Tool: run_command' in painted
        assert 'Background all (3)' in painted

        # Esc cancels cleanly with empty notice and moves nothing.
        cancel_script = Script(lists=[MenuResult(cancelled=True)], choices=[], texts=[])
        assert await open_background_picker(ui, runners=cancel_script.runners) == ''
        assert calls.requested == []

        # Pick a single tool call.
        pick_tool = Script(lists=[pick(candidates[1])], choices=[], texts=[])
        assert await open_background_picker(ui, runners=pick_tool.runners) == 'Moved `run_command` to background.'
        assert calls.requested == ['c1111111']

        # Remaining: 1 task + 1 tool -> pick the task.
        remaining = ui.background_candidates()
        assert len(remaining) == 2
        pick_task = Script(lists=[pick(remaining[0])], choices=[], texts=[])
        msg = await open_background_picker(ui, runners=pick_task.runners)
        assert msg.startswith('Moved task worker [') and '/tasks to inspect.' in msg
        assert 'not a result' in await pending

    # Test `BACKGROUND_ALL` selection across multiple tools.
    calls_all = _StubCalls([('a1', 'run_command', False), ('a2', 'run_code', False)])
    ui_all, _ = _tasks_with(calls_all)
    pick_all = Script(lists=[pick(BACKGROUND_ALL)], choices=[], texts=[])
    assert (
        await open_background_picker(ui_all, runners=pick_all.runners)
        == 'Moved `run_command`, `run_code` to background.'
    )

    # Edge cases on `background_candidate` and `background_all`: already-gone or stale-generation task/tool.
    stale_task = BackgroundCandidate(kind='task', id='missing', name='worker', label='Task: worker', detail='')
    running_record = task(task_id='live-gen-1')
    ui_all.owner.records[running_record.id] = running_record
    [stale_gen_task] = [c for c in ui_all.background_candidates() if c.id == running_record.id]
    assert stale_gen_task.generation == running_record.generation
    running_record.generation += 1
    stale_tool = BackgroundCandidate(
        kind='tool',
        id='missing',
        name='run_command',
        label='Tool: run_command',
        detail='',
        call=RunningCall('missing', 'run_command', False),
    )
    assert ui_all.background_candidate(stale_task) == 'No foreground tasks. /tasks opens the task inspector.'
    assert ui_all.background_candidate(stale_gen_task) == 'No foreground tasks. /tasks opens the task inspector.'
    assert running_record.background is False
    assert ui_all.background_candidate(stale_tool) == '`run_command` already finished.'
    assert ui_all.background_all([stale_tool]) == '`run_command` already finished.'
    assert ui_all.background_all([stale_tool, stale_tool]) == 'Foreground tool calls already finished.'
    assert ui_all.background_all([stale_task, stale_gen_task, stale_tool]) == (
        'No foreground tasks. /tasks opens the task inspector.'
    )
    assert running_record.background is False

    # `background_all` with only tasks.
    started2 = asyncio.Event()
    ui_tasks_only, _ = _tasks_with(None)

    async def wait_child(record: DelegationTask) -> str:
        started2.set()
        await asyncio.Event().wait()
        return 'unreachable'  # pragma: no cover

    async with ui_tasks_only.owner.opened():
        pending2 = asyncio.create_task(
            ui_tasks_only.owner.delegate(
                agent_name='worker',
                prompt='',
                conversation_id='root',
                model=None,
                background=False,
                resume=None,
                run=wait_child,
            )
        )
        await asyncio.wait_for(started2.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert ui_tasks_only.background_all(ui_tasks_only.background_candidates()) == (
            '1 task(s) moved to background. /tasks to inspect.'
        )
        assert 'not a result' in await pending2


@pytest.mark.parametrize('mode', ['single', 'picker'])
async def test_session_runtime_ctrl_b_backgrounds_running_tool_in_real_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: Literal['single', 'picker']
) -> None:
    started = asyncio.Event()
    started_count = 0
    release = asyncio.Event()
    invocations = 0
    expected_tools = 1 if mode == 'single' else 2

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        text = str(messages)
        if 'tool-finished' in text:
            yield 'all-finished'
            return
        if any(
            isinstance(part, ToolReturnPart) and 'running in background' in str(part.content)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        ):
            release.set()
            yield 'continuing-while-bg'
            return
        if mode == 'single':
            yield {0: DeltaToolCall(name='slow_tool', json_args='{}', tool_call_id='call_one')}
            return
        yield {
            0: DeltaToolCall(name='slow_tool', json_args='{}', tool_call_id='call_a'),
            1: DeltaToolCall(name='slow_tool', json_args='{}', tool_call_id='call_b'),
        }

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def slow_tool() -> str:
        nonlocal invocations, started_count
        invocations += 1
        started_count += 1
        if started_count >= expected_tools:
            started.set()
        await release.wait()
        return 'tool-finished'

    output = io.StringIO()
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, force_terminal=False),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )
    assert shell.tasks.calls is not None
    # Simulate an interactive `running_calls` hook on this non-TTY console test shell.
    shell.session.running_calls = lambda: shell.tasks.calls

    if mode == 'picker':
        # Choose "Background all (2)" (third item: DOWN, DOWN, ENTER) when the mid-turn picker opens.
        _feed(monkeypatch, Key.DOWN, Key.DOWN, Key.ENTER)

    async with shell.process, agent:

        async def trigger_ctrl_b() -> str:
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            return shell.tasks.promote()

        trigger_task = asyncio.create_task(trigger_ctrl_b())
        outcome = await shell.run_turn(TurnStart(text='run slow'))
        assert outcome.outcome == 'completed', outcome.error
        notice = await asyncio.wait_for(trigger_task, timeout=READINESS_WAIT_TIMEOUT)

    assert invocations == expected_tools
    if mode == 'single':
        assert notice == 'Moved `slow_tool` to background.'
    else:
        assert notice == ''
        assert 'Moved `slow_tool`, `slow_tool` to background.' in output.getvalue()
    assert shell.tasks.calls.live() == ()


async def test_request_background_picker_returns_unavailable_outside_turn(tmp_path: Path) -> None:
    shell = create_shell(
        Agent(),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )
    # Without an active turn `_mid_turn_commands` is `None`, so the Ctrl+B chord cannot open the picker.
    assert shell._request_background_picker() == 'unavailable'  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('key', [Key.ENTER, Key.ESCAPE])
async def test_session_runtime_picker_updates_editor_notice_and_handles_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    a_started = asyncio.Event()
    b_started = asyncio.Event()
    release_tools = asyncio.Event()
    picker_returned = asyncio.Event()
    notice_painted = asyncio.Event()

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if any(
            isinstance(part, ToolReturnPart)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        ):
            release_tools.set()
            yield 'done'
            return
        yield {
            0: DeltaToolCall(name='slow_a', json_args='{}', tool_call_id='call_a'),
            1: DeltaToolCall(name='slow_b', json_args='{}', tool_call_id='call_b'),
        }

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool_plain
    async def slow_a() -> str:
        a_started.set()
        await release_tools.wait()
        return 'a-done'

    @agent.tool_plain
    async def slow_b() -> str:
        b_started.set()
        await release_tools.wait()
        return 'b-done'

    _feed(monkeypatch, key)
    real_open = open_background_picker

    async def tracked_picker(tasks: Tasks) -> str:
        try:
            return await real_open(tasks)
        finally:
            picker_returned.set()

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.background_picker.open_background_picker', tracked_picker)

    surface = SurfaceTerminal(width=80, height=24)
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=surface, force_terminal=True, width=80, height=24),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )
    assert shell.terminal is not None
    assert shell.tasks.calls is not None

    notices_painted: list[str] = []
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        async with shell.process, agent, shell.terminal._opened(shell):  # pyright: ignore[reportPrivateUsage]
            editor = shell.terminal.editor
            assert editor is not None
            real_paint = editor.paint

            def spy_paint() -> None:
                notices_painted.append(editor.notice)
                real_paint()
                if editor.notice:
                    notice_painted.set()

            monkeypatch.setattr(editor, 'paint', spy_paint)
            turn_task = asyncio.create_task(shell.run_turn(TurnStart(text='run both')))
            await asyncio.wait_for(asyncio.gather(a_started.wait(), b_started.wait()), timeout=READINESS_WAIT_TIMEOUT)

            editor.feed('ctrl-b')
            await asyncio.wait_for(picker_returned.wait(), timeout=READINESS_WAIT_TIMEOUT)
            if key == Key.ENTER:
                await asyncio.wait_for(notice_painted.wait(), timeout=READINESS_WAIT_TIMEOUT)
                assert editor.notice == 'Moved `slow_a` to background.'
                assert 'Moved `slow_a` to background.' in notices_painted
                live = shell.tasks.calls.live()
                assert all(isinstance(call.run_id, str) for call in live)
                assert {(call.call_id, call.tool_name, call.backgrounded) for call in live} == {
                    ('call_a', 'slow_a', True),
                    ('call_b', 'slow_b', False),
                }
            else:
                assert all(not call.backgrounded for call in shell.tasks.calls.live())

            release_tools.set()
            outcome = await asyncio.wait_for(turn_task, timeout=READINESS_WAIT_TIMEOUT)
            assert outcome.outcome == 'completed', outcome.error
            if key == Key.ESCAPE:
                assert editor.notice == ''
                assert all(not notice for notice in notices_painted)


def _collect_turn_returns(messages: list[ModelMessage]) -> tuple[dict[str, object], bool]:
    returns: dict[str, object] = {}
    saw_bg_followup = False
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    returns[part.tool_name] = part.content
                elif '<tool_result tool_name="slow_tool"' in str(part):
                    saw_bg_followup = True
    return returns, saw_bg_followup


@pytest.mark.parametrize(
    ('mode', 'headless', 'force_terminal'),
    [('interactive', False, True), ('line', False, False), ('headless', True, False)],
)
async def test_create_shell_interactive_vs_headless_background_tools(
    tmp_path: Path, mode: Literal['interactive', 'line', 'headless'], headless: bool, force_terminal: bool
) -> None:
    coder_decl = PluginSettings(
        id='coder', factory='pydantic_ai_pax.builtin_plugins.coder', settings={'repo_context': False}
    )
    toolset: FunctionToolset[None] = FunctionToolset()
    slow_started = asyncio.Event()
    release_slow = asyncio.Event()
    seen_instructions: list[str | None] = []
    seen_tools: list[list[ToolDefinition]] = []
    seen_live: list[tuple[RunningCall, ...]] = []
    seen_returns: dict[str, object] = {}
    saw_bg_followup = False

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        nonlocal saw_bg_followup
        seen_instructions.append(info.instructions)
        seen_tools.append(list(info.function_tools))
        returns, followup = _collect_turn_returns(messages)
        seen_returns.update(returns)
        saw_bg_followup = saw_bg_followup or followup
        if saw_bg_followup:
            yield 'done'
            return
        if seen_returns:
            if 'running in background' in str(seen_returns.get('slow_tool', '')):
                release_slow.set()
                yield 'waiting'
                return
            yield 'done'
            return
        yield {
            0: DeltaToolCall(name='marked', json_args='{}', tool_call_id='c_marked'),
            1: DeltaToolCall(name='opt_tool', json_args='{}', tool_call_id='c_opt'),
            2: DeltaToolCall(name='slow_tool', json_args='{}', tool_call_id='c_slow'),
        }

    agent = create_stock_agent(FunctionModel(stream_function=stream_fn))
    shell = create_shell(
        agent,
        deps=None,
        plugins=(Capability[None](toolsets=[toolset]),),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=force_terminal),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / f'{mode}.db'),
        builtin_plugins=(coder_decl,),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=headless,
    )
    assert shell.tasks.calls is not None
    calls = shell.tasks.calls

    @toolset.tool_plain(metadata={'background': True})
    async def marked() -> str:
        return 'marked-fg'

    @toolset.tool_plain(metadata={'background': 'optional'})
    async def opt_tool() -> str:
        return 'opt-fg'

    @toolset.tool_plain
    async def slow_tool() -> str:
        seen_live.append(calls.live())
        slow_started.set()
        if mode == 'interactive':
            await release_slow.wait()
            return 'slow-bg'
        return 'slow-fg'

    await shell.loader.load('coder', reason='startup')
    assert not any(isinstance(cap, BackgroundTools) for cap in shell.loader.run_capabilities())

    async with shell.process, agent:
        if mode == 'interactive':

            async def trigger_ctrl_b() -> str:
                await asyncio.wait_for(slow_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
                return shell.tasks.promote()

            promote_task = asyncio.create_task(trigger_ctrl_b())
            outcome = await shell.run_turn(TurnStart(text='go'))
            assert outcome.outcome == 'completed', outcome.error
            assert await asyncio.wait_for(promote_task, timeout=READINESS_WAIT_TIMEOUT) == (
                'Moved `slow_tool` to background.'
            )
        else:
            outcome = await shell.run_turn(TurnStart(text='go'))
            assert outcome.outcome == 'completed', outcome.error
    await shell.close('exit')

    # None of the three shells injects background instructions, adds `run_in_background`, or auto-backgrounds marked tools.
    assert all('running in the background' not in (inst or '') for inst in seen_instructions)
    assert all(
        'run_in_background' not in tool_def.parameters_json_schema.get('properties', {})
        for step_tools in seen_tools
        for tool_def in step_tools
    )
    assert seen_returns['marked'] == 'marked-fg'
    assert seen_returns['opt_tool'] == 'opt-fg'

    if mode == 'interactive':
        assert any(call.tool_name == 'slow_tool' for snap in seen_live for call in snap)
        assert saw_bg_followup is True
    else:
        assert (shell.can_wake is False) == (mode == 'line')
        assert seen_live == [()]
        assert seen_returns['slow_tool'] == 'slow-fg'
        assert saw_bg_followup is False
    assert calls.live() == ()


async def test_stock_interactive_turn_instructions_and_tools_unchanged_by_background_tools(tmp_path: Path) -> None:
    toolset: FunctionToolset[None] = FunctionToolset()

    @toolset.tool_plain(metadata={'background': True})
    async def marked() -> str:
        return 'marked-fg'

    @toolset.tool_plain(annotations=ToolAnnotations(long_running=True))
    async def long_tool() -> str:
        return 'long-fg'

    @toolset.tool_plain(metadata={'background': 'optional'})
    async def opt_tool() -> str:
        return 'opt-fg'

    def _build_model(
        captured_instructions: list[str | None],
        captured_tools: list[list[ToolDefinition]],
        returns_seen: list[Mapping[str, object]],
    ) -> FunctionModel:
        async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            captured_instructions.append(info.instructions)
            captured_tools.append(list(info.function_tools))
            returns = {
                part.tool_name: part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, ToolReturnPart)
            }
            if returns:
                returns_seen.append(returns)
                yield 'done'
                return
            yield {
                0: DeltaToolCall(name='marked', json_args='{}', tool_call_id='c1'),
                1: DeltaToolCall(name='long_tool', json_args='{}', tool_call_id='c2'),
                2: DeltaToolCall(name='opt_tool', json_args='{}', tool_call_id='c3'),
            }

        return FunctionModel(stream_function=stream_fn)

    test_plugin = Capability[None](toolsets=[toolset], id='test_tools')
    with_bg_instructions: list[str | None] = []
    with_bg_tools: list[list[ToolDefinition]] = []
    with_bg_returns: list[Mapping[str, object]] = []
    agent_with = create_stock_agent(_build_model(with_bg_instructions, with_bg_tools, with_bg_returns))

    shell_with = create_shell(
        agent_with,
        deps=None,
        plugins=(test_plugin,),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'with.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )

    without_bg_instructions: list[str | None] = []
    without_bg_tools: list[list[ToolDefinition]] = []
    without_bg_returns: list[Mapping[str, object]] = []
    agent_without = create_stock_agent(_build_model(without_bg_instructions, without_bg_tools, without_bg_returns))

    shell_without = create_shell(
        agent_without,
        deps=None,
        plugins=(test_plugin,),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'without.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )
    shell_without.session.running_calls = lambda: None

    async with shell_with.process, agent_with:
        outcome_with = await shell_with.run_turn(TurnStart(text='go'))
        assert outcome_with.outcome == 'completed', outcome_with.error
    await shell_with.close('exit')

    async with shell_without.process, agent_without:
        outcome_without = await shell_without.run_turn(TurnStart(text='go'))
        assert outcome_without.outcome == 'completed', outcome_without.error
    await shell_without.close('exit')

    # Interactive `BackgroundTools(tools=[], calls=...)` leaves instructions, tool schemas, and foreground runs unchanged.
    assert with_bg_instructions == without_bg_instructions
    assert with_bg_tools == without_bg_tools
    assert with_bg_returns == [{'marked': 'marked-fg', 'long_tool': 'long-fg', 'opt_tool': 'opt-fg'}]
    assert without_bg_returns == with_bg_returns


async def test_interactive_stock_delegated_child_excluded_from_parent_running_calls(tmp_path: Path) -> None:
    parent_saw_live: list[tuple[RunningCall, ...]] = []
    child_saw_live: list[tuple[RunningCall, ...]] = []

    def _decide(messages: list[ModelMessage]) -> tuple[str | None, DeltaToolCalls | None]:
        returns = [
            part.tool_name
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        if any(
            'subtask' in str(part)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        ):
            if 'leaf' in returns:
                return 'child-done', None
            return None, {0: DeltaToolCall(name='leaf', json_args='{}', tool_call_id='child_leaf')}
        if 'delegate_task' in returns:
            return 'parent-done', None
        if 'top_tool' in returns:
            return None, {
                0: DeltaToolCall(
                    name='delegate_task',
                    json_args='{"agent_name": "self", "task": "subtask"}',
                    tool_call_id='parent_delegate',
                )
            }
        return None, {0: DeltaToolCall(name='top_tool', json_args='{}', tool_call_id='parent_top')}

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        text, tool_calls = _decide(messages)
        if text is not None:
            yield text
        else:
            assert tool_calls is not None
            yield tool_calls

    agent = create_stock_agent(FunctionModel(stream_function=stream_fn))
    toolset: FunctionToolset[None] = FunctionToolset()

    shell = create_shell(
        agent,
        deps=None,
        plugins=(SubAgents(include_self=True), Capability[None](toolsets=[toolset])),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'deleg.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )
    assert shell.tasks.calls is not None
    calls = shell.tasks.calls

    @toolset.tool_plain
    async def top_tool() -> str:
        parent_saw_live.append(calls.live())
        return 'top-ok'

    @toolset.tool_plain
    async def leaf() -> str:
        child_saw_live.append(calls.live())
        return 'leaf-ok'

    async with shell.process, agent:
        outcome = await shell.run_turn(TurnStart(text='top'))
        assert outcome.outcome == 'completed', outcome.error
    await shell.close('exit')

    # Parent foreground tool was tracked, while the delegated `self` child's `leaf` call never entered `calls`.
    assert any(call.tool_name == 'top_tool' for snap in parent_saw_live for call in snap)
    assert child_saw_live != []
    assert all(call.tool_name != 'leaf' for snap in child_saw_live for call in snap)
    assert calls.live() == ()


async def test_second_ctrl_b_while_picker_pending_is_noop_through_terminal_chords(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    both_started = asyncio.Event()
    release_tools = asyncio.Event()
    picker_entered = asyncio.Event()
    picker_release = asyncio.Event()
    started_count = 0

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if any(
            isinstance(part, ToolReturnPart)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        ):
            release_tools.set()
            yield 'done'
            return
        yield {
            0: DeltaToolCall(name='slow_tool', json_args='{"label": "a"}', tool_call_id='call_a'),
            1: DeltaToolCall(name='slow_tool', json_args='{"label": "b"}', tool_call_id='call_b'),
        }

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool_plain
    async def slow_tool(label: str) -> str:
        nonlocal started_count
        started_count += 1
        if started_count == 2:
            both_started.set()
        await release_tools.wait()
        return f'finished-{label}'

    async def fake_picker(tasks: Tasks) -> str:
        picker_entered.set()
        await picker_release.wait()
        return ''

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.background_picker.open_background_picker', fake_picker)

    surface = SurfaceTerminal(width=80, height=24)
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=surface, force_terminal=True, width=80, height=24),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
    )
    assert shell.terminal is not None
    assert shell.tasks.calls is not None

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        async with shell.process, agent, shell.terminal._opened(shell):  # pyright: ignore[reportPrivateUsage]
            editor = shell.terminal.editor
            assert editor is not None
            turn_task = asyncio.create_task(shell.run_turn(TurnStart(text='run both')))
            await asyncio.wait_for(both_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

            # Two Ctrl+B presses through the real terminal chord handler before the overlay opens.
            editor.feed('ctrl-b')
            assert editor.notice == ''
            editor.feed('ctrl-b')
            assert editor.notice == 'Background picker already opening.'
            # Neither tool was backgrounded by the second Ctrl+B.
            assert all(not call.backgrounded for call in shell.tasks.calls.live())

            await asyncio.wait_for(picker_entered.wait(), timeout=READINESS_WAIT_TIMEOUT)
            # Pressing Ctrl+B again while the picker overlay is active also stays a no-op.
            editor.feed('ctrl-b')
            assert editor.notice == 'Background picker already opening.'
            assert all(not call.backgrounded for call in shell.tasks.calls.live())

            picker_release.set()
            release_tools.set()
            outcome = await asyncio.wait_for(turn_task, timeout=READINESS_WAIT_TIMEOUT)
            assert outcome.outcome == 'completed', outcome.error


@pytest.mark.parametrize('choose', ['reused', 'all'])
async def test_picker_does_not_promote_replacement_when_call_id_is_reused(
    monkeypatch: pytest.MonkeyPatch, choose: Literal['reused', 'all']
) -> None:
    calls = RunningCalls()
    first_started = asyncio.Event()
    first_release = asyncio.Event()
    other_started = asyncio.Event()
    replacement_started = asyncio.Event()
    replacement_release = asyncio.Event()
    other_release = asyncio.Event()
    picker_waiting = asyncio.Event()
    picker_continue = asyncio.Event()
    dup_invocations = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        if not returns:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='dup_tool', args='{}', tool_call_id='dup'),
                    ToolCallPart(tool_name='other_tool', args='{}', tool_call_id='other'),
                ]
            )
        if (
            'dup-1' in returns
            and 'dup-2' not in returns
            and not any(isinstance(r, str) and 'running in background' in r for r in returns)
        ):
            return ModelResponse(parts=[ToolCallPart(tool_name='dup_tool', args='{}', tool_call_id='dup')])
        other_release.set()
        replacement_release.set()
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(FunctionModel(model_fn), capabilities=[BackgroundTools(calls=calls)])

    @agent.tool_plain
    async def dup_tool() -> str:
        nonlocal dup_invocations
        dup_invocations += 1
        if dup_invocations == 1:
            first_started.set()
            await first_release.wait()
            return 'dup-1'
        replacement_started.set()
        await replacement_release.wait()
        return 'dup-2'

    @agent.tool_plain
    async def other_tool() -> str:
        other_started.set()
        await other_release.wait()
        return 'other-done'

    # Pause inside the picker worker while call 'dup' finishes and a replacement call reuses 'dup'.
    async def paused_worker(fn: object) -> object:
        picker_waiting.set()
        await picker_continue.wait()
        assert callable(fn)
        return fn()

    monkeypatch.setattr('pydantic_ai_pax.ui.menus.background_picker.run_worker', paused_worker)
    ui, _ = _tasks_with(calls=calls)

    async with agent:
        run_task = asyncio.create_task(agent.run('start', conversation_id='root'))
        await asyncio.wait_for(first_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await asyncio.wait_for(other_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        initial = ui.background_candidates()
        assert len(initial) == 2
        choice_target = initial[0] if choose == 'reused' else BACKGROUND_ALL
        script = Script(lists=[pick(choice_target)], choices=[], texts=[])

        picker_task = asyncio.create_task(open_background_picker(ui, runners=script.runners))
        await asyncio.wait_for(picker_waiting.wait(), timeout=READINESS_WAIT_TIMEOUT)

        # Finish step 1 so step 2 starts a brand-new call reusing tool_call_id='dup'.
        first_release.set()
        other_release.set()
        await asyncio.wait_for(replacement_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

        picker_continue.set()
        message = await asyncio.wait_for(picker_task, timeout=READINESS_WAIT_TIMEOUT)
        [live_dup] = calls.live()
        assert isinstance(live_dup.run_id, str)
        assert live_dup == RunningCall('dup', 'dup_tool', False, run_id=live_dup.run_id)
        expected = '`dup_tool` already finished.' if choose == 'reused' else 'Foreground tool calls already finished.'
        assert message == expected

        replacement_release.set()
        result = await asyncio.wait_for(run_task, timeout=READINESS_WAIT_TIMEOUT)
        assert result.output == 'done'


async def test_background_task_rejects_finished_already_backgrounded_and_non_backgroundable() -> None:
    calls = _StubCalls([('t1', 'run_command', False)])
    ui, _ = _tasks_with(calls=calls)

    finished = task(task_id='finished-1')
    finished.status = 'finished'
    already_bg = task(task_id='bg-1')
    already_bg.background = True
    non_bg = task(task_id='nonbg-1')
    non_bg.backgroundable = False
    for record in (finished, already_bg, non_bg):
        ui.owner.records[record.id] = record

    finished_cand = BackgroundCandidate(
        kind='task', id=finished.id, name='worker', label='Task: worker', detail='', generation=finished.generation
    )
    already_bg_cand = BackgroundCandidate(
        kind='task', id=already_bg.id, name='worker', label='Task: worker', detail='', generation=already_bg.generation
    )
    non_bg_cand = BackgroundCandidate(
        kind='task', id=non_bg.id, name='worker', label='Task: worker', detail='', generation=non_bg.generation
    )
    tool_cand = ui.background_candidates()[0]

    assert ui.background_candidate(finished_cand) == 'No foreground tasks. /tasks opens the task inspector.'
    assert ui.background_candidate(already_bg_cand) == 'No foreground tasks. /tasks opens the task inspector.'
    assert ui.background_candidate(non_bg_cand) == 'This workspace cannot outlive its parent run'
    assert ui.background_all([finished_cand, already_bg_cand, non_bg_cand]) == (
        'No foreground tasks. /tasks opens the task inspector.'
    )
    # In a mixed `background_all`, finished/already-backgrounded tasks are not counted alongside a live tool.
    assert ui.background_all([finished_cand, already_bg_cand, tool_cand]) == 'Moved `run_command` to background.'


def test_tool_call_id_and_name_control_bytes_are_escaped_in_picker_and_panel() -> None:
    dirty_id = '\x1b[31mc\n\x07d123456'
    dirty_name = 'run\x1b[2J\ncmd\t'
    now = [0.0]
    calls = _StubCalls([(dirty_id, dirty_name, False), ('other-id', 'ok_tool', True)])
    ui, _ = _tasks_with(calls=calls, clock=lambda: now[0])

    # Picker candidate label and detail escape control bytes and line breaks in both tool_name and call_id[:8].
    [candidate] = ui.background_candidates()
    assert candidate.id == dirty_id
    for text in (candidate.name, candidate.label, candidate.detail):
        assert '\x1b' not in text
        assert '\x07' not in text
    assert '\n' not in candidate.label
    assert '\t' not in candidate.label
    assert '\\x1b[31mc\\x0a\\x07' in candidate.label
    assert '\\x1b[31mc\\x0a\\x07' in candidate.detail
    assert 'run\\x1b[2J\\x0acmd\\x09' in candidate.label

    # Live panel hint escapes tool_name control bytes too.
    ui.rows('*')
    now[0] += TOOL_HINT_DELAY
    hint_rows = ui.rows('*')
    assert any('run\\x1b[2J\\x0acmd\\x09' in row for row in hint_rows)
    assert all('\x07' not in row and '\n' not in row for row in hint_rows)

    # Single-tool Ctrl+B promotion escapes tool_name control bytes and moves it to background.
    notice = ui.promote()
    assert notice == 'Moved `run\\x1b[2J\\x0acmd\\x09` to background.'

    # Backgrounded tool panel row escapes call_id[:8] and tool_name control bytes (no injected ESC/BEL/LF).
    bg_rows = ui.rows('*')
    tool_row = next(row for row in bg_rows if 'run\\x1b[2J\\x0acmd\\x09' in row)
    assert '[\\x1b[31mc\\x0a\\x07]' in tool_row
    assert '\x07' not in tool_row
    assert '\n' not in tool_row
    assert '\x1b[31m' not in tool_row
    assert '\x1b[2J' not in tool_row


async def _wait_for_condition(shell: SessionRuntime[None, str], predicate: object) -> None:
    assert callable(predicate)
    matched = asyncio.Event()

    def _check() -> None:
        if predicate():
            matched.set()

    unsubscribe = shell.process.live.subscribe(_check)
    try:
        _check()
        await asyncio.wait_for(matched.wait(), timeout=READINESS_WAIT_TIMEOUT)
    finally:
        unsubscribe()


def _bg_result_parts(messages: list[ModelMessage]) -> list[BackgroundToolResultPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, BackgroundToolResultPart)
    ]


def _saw_bg_tool_result(messages: list[ModelMessage], tool_name: str) -> bool:
    needle = f'<tool_result tool_name="{tool_name}"'
    return any(
        isinstance(part, BackgroundToolResultPart) and part.tool_name == tool_name or needle in str(part)
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
    )


async def test_ctrl_b_frees_turn_runs_queued_prompt_before_tool_finishes_and_delivers_once(tmp_path: Path) -> None:
    """Ctrl+B frees the turn so queued prompts run before the slow tool finishes, then wakes with the result once."""
    slow_started = asyncio.Event()
    release_slow = asyncio.Event()
    quick_answered = asyncio.Event()
    automated_answered = asyncio.Event()
    invocations = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if _saw_bg_tool_result(messages, 'slow_tool'):
            automated_answered.set()
            yield 'got-bg-result'
            return
        user_texts = [
            str(part.content)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart)
        ]
        if user_texts and user_texts[-1] == 'answer quickly':
            quick_answered.set()
            yield 'quick-answer'
            return
        if any(
            isinstance(part, ToolReturnPart) and 'running in background' in str(part.content)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        ):
            yield 'continuing-while-bg'
            return
        yield {0: DeltaToolCall(name='slow_tool', json_args='{}', tool_call_id='call_slow_1')}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def slow_tool() -> str:
        nonlocal invocations
        invocations += 1
        slow_started.set()
        await release_slow.wait()
        return 'slow-tool-value'

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full', code_mode=False, busy_delivery='after-turn'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    shell.shown_in(None)
    assert shell.can_wake is True
    cid = shell.session.summary.id

    async def drive() -> None:
        shell.send_input('start slow')
        await asyncio.wait_for(slow_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
        # Queue a follow-up prompt while slow_tool is running, then background slow_tool with Ctrl+B.
        shell.send_input('answer quickly')
        assert shell.tasks.promote() == 'Moved `slow_tool` to background.'
        # Repeated Ctrl+B is harmless once already moved to background.
        assert shell.tasks.promote() == 'No foreground tasks. /tasks opens the task inspector.'

        # Queued prompt MUST complete BEFORE slow_tool is released.
        await asyncio.wait_for(quick_answered.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await _wait_for_condition(shell, lambda: not shell.handling and not shell.turning)
        assert not release_slow.is_set()
        assert invocations == 1
        assert shell.tasks.running() is True
        assert shell.tasks.tools_busy(cid) is True
        assert shell.background_running() is True
        assert shell.idle is False
        assert _bg_result_parts(shell.session.messages) == []

        # Now let slow_tool finish while idle: automated wake-up delivers BackgroundToolResultPart once.
        release_slow.set()
        await asyncio.wait_for(automated_answered.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await _wait_for_condition(shell, lambda: shell.idle)
        shell.send_input('/exit')

    async with shell.process, agent:
        driver = asyncio.create_task(drive())
        reason = await asyncio.wait_for(shell.loop(), timeout=READINESS_WAIT_TIMEOUT)
        await asyncio.wait_for(driver, timeout=READINESS_WAIT_TIMEOUT)
    await shell.close(reason)

    assert reason == 'exit'
    assert invocations == 1
    bg_parts = _bg_result_parts(shell.session.messages)
    assert len(bg_parts) == 1
    assert bg_parts[0].tool_name == 'slow_tool'
    assert bg_parts[0].tool_call_id == 'call_slow_1'
    assert 'slow-tool-value' in str(bg_parts[0].content)
    # Automated follow-up did not fabricate a UserPromptPart.
    user_prompts = [
        str(part.content)
        for msg in shell.session.messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart)
    ]
    assert user_prompts == ['start slow', 'answer quickly']
    assert shell.tasks.running() is False
    assert shell.tasks.waiting(cid) is False
    assert shell.tasks.tools_busy(cid) is False


async def test_detached_tool_switch_delete_close_and_queue_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Conversation switch isolates results, delete/close cancel live tools, and queue handles edge cases."""
    started = asyncio.Event()
    cleaned_up = asyncio.Event()
    woken_delivered = asyncio.Event()
    mode = 'finish'

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        call_id = f'call_{mode}'
        called_this_mode = any(
            isinstance(part, ToolReturnPart) and part.tool_call_id == call_id
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        )
        if mode == 'finish' and _saw_bg_tool_result(messages, 'slow_tool'):
            woken_delivered.set()
            yield 'saw-bg'
            return
        if called_this_mode:
            yield 'bg-started'
            return
        user_texts = [
            str(part.content)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart)
        ]
        if user_texts and user_texts[-1] == 'plain':
            yield 'plain-reply'
            return
        yield {0: DeltaToolCall(name='slow_tool', json_args='{}', tool_call_id=call_id)}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def slow_tool() -> str:
        started.set()
        try:
            await asyncio.Event().wait()
            return 'unreachable'  # pragma: no cover
        finally:
            cleaned_up.set()

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    shell.shown_in(None)

    async with shell.process, agent:
        # 1. Start slow_tool in conv_1, background it, switch to conv_2 via `clear()` before it finishes.
        conv_1 = shell.session.summary.id

        async def promote_once() -> str:
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            return shell.tasks.promote()

        promote_task = asyncio.create_task(promote_once())
        out_1 = await shell.run_turn(TurnStart(text='run slow'))
        assert out_1.outcome == 'completed', out_1.error
        assert (
            await asyncio.wait_for(promote_task, timeout=READINESS_WAIT_TIMEOUT) == 'Moved `slow_tool` to background.'
        )

        # Switching away via `clear()` cancels conv_1's detached tool and writes the resolved outcome into conv_1.
        await shell.session.clear()
        conv_2 = shell.session.summary.id
        assert conv_2 != conv_1
        assert cleaned_up.is_set()
        assert shell.tasks.running() is False
        assert shell.tasks.waiting(conv_1) is False
        assert shell.tasks.waiting(conv_2) is False
        out_2 = await shell.run_turn(TurnStart(text='plain'))
        assert out_2.outcome == 'completed', out_2.error
        assert _bg_result_parts(shell.session.messages) == []

        # Resume conv_1 -> restored history already contains the cancelled outcome, and next request sees it.
        await shell.session.resume(conv_1)
        assert shell.tasks.waiting(conv_1) is False
        resumed_parts = _bg_result_parts(shell.session.messages)
        assert len(resumed_parts) == 1
        assert resumed_parts[0].outcome == 'failed'
        assert 'cancelled because the session closed' in str(resumed_parts[0].content)
        out_next = await shell.run_turn(TurnStart(text='plain'))
        assert out_next.outcome == 'completed', out_next.error
        assert woken_delivered.is_set()

        # 2. Delete conversation cancels live detached tool for that conversation without persisting.
        mode = 'del'
        started.clear()
        cleaned_up.clear()
        promote_del = asyncio.create_task(promote_once())
        assert (await shell.run_turn(TurnStart(text='run slow'))).outcome == 'completed'
        assert await asyncio.wait_for(promote_del, timeout=READINESS_WAIT_TIMEOUT) == 'Moved `slow_tool` to background.'
        await shell.session.deleted(conv_1)
        await asyncio.wait_for(cleaned_up.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert shell.tasks.running() is False
        assert shell.tasks.waiting(conv_1) is False

        # 3. Session close cancels and drains still-running detached tool and persists its outcome.
        mode = 'close'
        started.clear()
        cleaned_up.clear()
        promote_close = asyncio.create_task(promote_once())
        assert (await shell.run_turn(TurnStart(text='run slow'))).outcome == 'completed'
        assert await asyncio.wait_for(promote_close, timeout=READINESS_WAIT_TIMEOUT) == (
            'Moved `slow_tool` to background.'
        )

    await shell.close('exit')
    assert cleaned_up.is_set()
    assert shell.tasks.running() is False
    closed_parts = _bg_result_parts(shell.session.messages)
    assert any(
        p.tool_call_id == 'call_close'
        and p.outcome == 'failed'
        and 'cancelled because the session closed' in str(p.content)
        for p in closed_parts
    )

    # 4. Direct unit coverage for `_DetachedToolQueue` & `BackgroundToolReports` edge branches.
    wakes: list[str] = []
    ui = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: 'c1',
        directory=None,
        detach_tools=True,
        can_wake=lambda: True,
        wake_session=lambda: wakes.append('woke'),
    )
    queue = ui._tool_queue  # pyright: ignore[reportPrivateUsage]
    part = BackgroundToolResultPart(
        content='ok',
        source=ToolResultSource(tool_name='slow', tool_call_id='call-q'),
        tool_name='slow',
        tool_call_id='call-q',
    )
    comp = BackgroundCallCompletion(
        call_id='call-q', tool_name='slow', run_id='r1', conversation_id='c1', outcome='ok', part=part
    )
    # Closed-queue deliver returns None -> keeps item pending without waking.
    queue.record(comp)
    assert wakes == ['woke']
    with queue.receiving(conversation_id='c1', deliver=lambda p, pr: None, dequeue=lambda eid: False):
        pass
    assert queue.waiting('c1') is True
    assert len(wakes) == 1

    # Failed run re-queues unacknowledged in-flight item without waking.
    dequeued: list[str] = []
    with pytest.raises(RuntimeError, match='boom'):
        with queue.receiving(
            conversation_id='c1',
            deliver=lambda p, pr: 'enq-1',
            dequeue=lambda eid: (dequeued.append(eid), True)[1],
        ):
            raise RuntimeError('boom')
    assert queue.waiting('c1') is True
    assert len(wakes) == 1

    # Successful run where completion arrived mid-turn but wasn't drained -> wakes on exit.
    comp2 = BackgroundCallCompletion(
        call_id='call-q2', tool_name='slow', run_id='r1', conversation_id='c1', outcome='ok', part=part
    )
    with queue.receiving(conversation_id='c1', deliver=lambda p, pr: 'enq-2', dequeue=lambda eid: True):
        queue.acknowledge('enq-2')
        queue.acknowledge('unknown-enq')
        # Duplicate of already-delivered completion is ignored.
        queue.record(comp)
        assert queue.waiting('c1') is False
        queue.record(comp2)
    assert wakes == ['woke', 'woke']
    assert queue.waiting('c1') is True

    # Clear with matching in-flight item dequeues it; clear(conversation_id=None) clears everything.
    with queue.receiving(
        conversation_id='c1',
        deliver=lambda p, pr: 'enq-3',
        dequeue=lambda eid: (dequeued.append(eid), True)[1],
    ):
        queue.clear(conversation_id='other')
        assert dequeued == []
        queue.clear(conversation_id='c1')
        assert dequeued == ['enq-3']
    # Nested receivers: inner exit leaves outer receiver and its in-flight entries intact.
    queue.record(comp2)
    with queue.receiving(conversation_id='c1', deliver=lambda p, pr: 'outer-enq', dequeue=lambda eid: True):
        with queue.receiving(conversation_id='c1', deliver=lambda p, pr: 'inner-enq', dequeue=lambda eid: True):
            pass
        assert queue.waiting('c1') is False
        queue.acknowledge('outer-enq')
    queue.clear()
    # `wake_if_waiting` wakes when pending and is a no-op when empty; `record` for another conversation does not wake.
    ui.wake_if_waiting()
    before_wakes = len(wakes)
    comp_other = BackgroundCallCompletion(
        call_id='call-other', tool_name='slow', run_id='r1', conversation_id='other', outcome='ok', part=part
    )
    queue.record(comp_other)
    assert len(wakes) == before_wakes
    with queue.suppress_wake():
        queue.record(
            BackgroundCallCompletion(
                call_id='call-suppressed', tool_name='slow', run_id='r1', conversation_id='c1', outcome='ok', part=part
            )
        )
    assert len(wakes) == before_wakes
    ui.wake_if_waiting()
    assert len(wakes) == before_wakes + 1
    queue.clear()
    # `aclose_tools`/`clear_tools`/`drain_tools` when `calls` is None are no-ops.
    ui_no_calls, _ = _tasks_with(None)
    assert await ui_no_calls.drain_tools('closed') == []
    await ui_no_calls.aclose_tools()
    await ui_no_calls.clear_tools(conversation_id='c1')

    # `BackgroundToolReports` pause (`DeferredToolRequests`) and `UserError` on closed `ctx.enqueue`.
    async def _pause_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='need_approval', json_args='{}', tool_call_id='a1')}

    pause_agent = Agent(
        FunctionModel(stream_function=_pause_stream),
        output_type=[str, DeferredToolRequests],
        capabilities=[ui.tool_reports()],
    )

    @pause_agent.tool_plain(requires_approval=True)
    def need_approval() -> str:
        return 'approved'  # pragma: no cover

    comp_pause = BackgroundCallCompletion(
        call_id='call-pause', tool_name='slow', run_id='r2', conversation_id='c1', outcome='ok', part=part
    )
    res_pause = await pause_agent.run('pause', conversation_id='c1')
    assert isinstance(res_pause.output, DeferredToolRequests)

    # A run whose queue raises `UserError` on `enqueue` keeps the completion pending without waking.
    queue.record(comp_pause)

    def _refuse_enqueue(self: RunContext[object], *args: object, **kwargs: object) -> str:
        raise UserError('run ended')

    async def _ok_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'ok'

    plain_agent = Agent(
        FunctionModel(stream_function=_ok_stream),
        capabilities=[ui.tool_reports()],
    )
    with monkeypatch.context() as patch:
        patch.setattr(RunContext, 'enqueue', _refuse_enqueue)
        res_closed = await plain_agent.run('hi', conversation_id='c1')
        assert res_closed.output == 'ok'
    assert queue.waiting('c1') is True
    queue.clear()


async def test_tasks_command_stop_and_open_tasks_for_backgrounded_tool(tmp_path: Path) -> None:
    """`/tasks` and `/tasks stop ID` inspect and cancel live Ctrl+B backgrounded tool calls."""
    from termflow.live import LiveApp

    from tests.pax.live_script import press

    started = asyncio.Event()
    cleaned_up = asyncio.Event()
    call_counter = 0
    seen_requests: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen_requests.append(list(messages))
        user_texts = [
            str(part.content)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart)
        ]
        if 'after stop' in user_texts and call_counter == 1:
            yield 'saw-cancelled'
            return
        call_id = f'toolcall_{call_counter}'
        if any(
            isinstance(part, ToolReturnPart) and part.tool_call_id == call_id
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        ):
            yield 'running-in-bg'
            return
        yield {0: DeltaToolCall(name='slow_tool', json_args='{}', tool_call_id=call_id)}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def slow_tool() -> str:
        started.set()
        try:
            await asyncio.Event().wait()
            return 'unreachable'  # pragma: no cover
        finally:
            cleaned_up.set()

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    shell.shown_in(None)

    async def start_and_background() -> BackgroundToolRecord:
        nonlocal call_counter
        call_counter += 1
        started.clear()
        cleaned_up.clear()

        async def promote() -> str:
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            return shell.tasks.promote()

        promote_task = asyncio.create_task(promote())
        outcome = await shell.run_turn(TurnStart(text=f'run {call_counter}'))
        assert outcome.outcome == 'completed', outcome.error
        assert await asyncio.wait_for(promote_task, timeout=READINESS_WAIT_TIMEOUT) == (
            'Moved `slow_tool` to background.'
        )
        return shell.tasks.tool_records()[-1]

    async with shell.process, agent:
        # 1. `/tasks stop ID` cancels the live detached tool; background/resume refuse clearly.
        rec1 = await start_and_background()
        assert rec1.status == 'running' and rec1.tool_name == 'slow_tool'
        with pytest.raises(ValueError, match='already running in the background'):
            await shell.tasks_command(['background', rec1.id[:8]])
        with pytest.raises(ValueError, match='cannot be resumed'):
            await shell.tasks_command(['resume', rec1.id[:8]])

        stopped_msg = await shell.tasks_command(['stop', rec1.id[:8]])
        assert stopped_msg == f'Stopped tool `slow_tool` [{rec1.id[:8]}].'
        await asyncio.wait_for(cleaned_up.wait(), timeout=READINESS_WAIT_TIMEOUT)
        cid = shell.session.summary.id
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not shell.tasks.waiting(cid):
                await anyio.lowlevel.checkpoint()
        assert rec1.status == 'finished' and rec1.outcome == 'cancelled'
        assert shell.tasks.waiting(cid) is True
        with pytest.raises(ValueError, match='already finished'):
            await shell.tasks_command(['stop', rec1.id[:8]])

        # The cancelled call delivers a failed `BackgroundToolResultPart` on the model's next request.
        after_stop = await shell.run_turn(TurnStart(text='after stop'))
        assert after_stop.outcome == 'completed', after_stop.error
        assert shell.tasks.waiting(cid) is False
        last_req_str = str(seen_requests[-1])
        assert '<tool_result tool_name="slow_tool"' in last_req_str
        assert 'outcome="failed"' in last_req_str
        assert 'cancelled' in last_req_str
        cancelled_parts = [p for p in _bg_result_parts(shell.session.messages) if p.tool_call_id == rec1.call_id]
        assert len(cancelled_parts) == 1
        assert cancelled_parts[0].outcome == 'failed'
        assert 'cancelled' in str(cancelled_parts[0].content)

        # 2. `/tasks` live inspector (`open_tasks`) displays the backgrounded tool and cancels it on Ctrl+X.
        rec2 = await start_and_background()
        screens: list[str] = []

        def run_view(app: LiveApp) -> None:
            app.running = True
            screens.append(press(app, 'ctrl-x', 'escape'))

        assert await open_tasks(shell.tasks, run=run_view) == ''
        await asyncio.wait_for(cleaned_up.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert rec2.status == 'finished' and rec2.outcome == 'cancelled'
        assert 'slow_tool' in screens[0] and 'Stopped' in screens[0]

    await shell.close('exit')

    # 3. Direct unit checks for `Tasks` tool-record edge branches (suffixing, conversation filter, resolve_target, stop_tool).
    conv = ['c1']
    stub_calls = _StubCalls([('same_id', 'cmd_a', True), ('fg_only', 'fg_cmd', False)])
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: conv[0], directory=None, calls=stub_calls)
    [r1] = ui.tool_records()
    assert r1.id == 'same_id' and r1.status == 'running'
    # Conversation isolation: other conversation sees none, and `_tool_record` returns None.
    conv[0] = 'c2'
    assert ui.tool_records() == ()
    assert ui.is_tool('same_id') is False
    with pytest.raises(LookupError):
        ui.stop_tool('same_id')
    conv[0] = 'c1'

    # Leaving `calls.live()` before `_on_tool_complete` fires must NOT fabricate `'ok'`.
    stub_calls.entries.clear()
    [r1_pending] = ui.tool_records()
    assert r1_pending.status == 'running' and r1_pending.outcome is None

    # Reusing the same `call_id` on a new `run_id` allocates a suffixed record id (`same_id#1`).
    rec_dup = ui._record_background_tool(RunningCall('same_id', 'cmd_b', True, run_id='run-2'))  # pyright: ignore[reportPrivateUsage]
    assert rec_dup.id == 'same_id#1'
    # If `calls.cancel` refuses (e.g. already gone), `stop_tool` marks it finished and raises ValueError.
    with pytest.raises(ValueError, match='already finished'):
        ui.stop_tool(rec_dup.id)
    assert rec_dup.status == 'finished'

    # `resolve_target` matches unique prefix, rejects ambiguous/unknown, and resolves delegated tasks too.
    t1 = task(task_id='unique_task_1234', conversation_id='c1')
    ui.owner.records[t1.id] = t1
    assert ui.resolve_target('unique_task') is t1
    assert ui.resolve_target('same_id#') is rec_dup
    with pytest.raises(ValueError, match='unknown or ambiguous'):
        ui.resolve_target('same_id')
    with pytest.raises(ValueError, match='unknown or ambiguous'):
        ui.resolve_target('missing')
    # `_on_tool_complete` on an untracked completion still queues without failing.
    ui._on_tool_complete(  # pyright: ignore[reportPrivateUsage]
        BackgroundCallCompletion(
            call_id='untracked', tool_name='x', run_id='r0', conversation_id='c1', outcome='cancelled', part=None
        )
    )


async def test_reused_call_id_in_same_run_delivers_both_results_and_creates_two_records(tmp_path: Path) -> None:
    """Two invocations reusing the same `tool_call_id` in one run both deliver and get distinct records."""
    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    invocations = 0
    step = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal step
        step += 1
        if step == 1:
            yield {0: DeltaToolCall(name='slow_tool', json_args='{"label": "first"}', tool_call_id='dup')}
            return
        if step == 2:
            # Release invocation 1 before ending so `after_node_run` drains and acknowledges it inside this same run.
            release[0].set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while not shell.tasks.waiting(shell.session.summary.id):
                    await anyio.lowlevel.checkpoint()
            yield 'end-after-first'
            return
        if step == 3:
            # Invocation 1 has now been delivered & acknowledged in this run; reuse `tool_call_id='dup'` in the same run!
            assert 'result-first' in str(messages)
            yield {0: DeltaToolCall(name='slow_tool', json_args='{"label": "second"}', tool_call_id='dup')}
            return
        if step == 4:
            yield 'end-after-second'
            return
        yield 'delivered-second'

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def slow_tool(label: str) -> str:
        nonlocal invocations
        idx = invocations
        invocations += 1
        started[idx].set()
        await release[idx].wait()
        return f'result-{label}'

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    shell.shown_in(None)
    cid = shell.session.summary.id

    async def promote_both() -> None:
        await asyncio.wait_for(started[0].wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert shell.tasks.promote() == 'Moved `slow_tool` to background.'
        await asyncio.wait_for(started[1].wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert shell.tasks.promote() == 'Moved `slow_tool` to background.'

    async with shell.process, agent:
        promoter = asyncio.create_task(promote_both())
        outcome = await shell.run_turn(TurnStart(text='run reused'))
        assert outcome.outcome == 'completed', outcome.error
        await asyncio.wait_for(promoter, timeout=READINESS_WAIT_TIMEOUT)

        # Release invocation 2 after the run ends and verify it is NOT treated as already delivered.
        release[1].set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not shell.tasks.waiting(cid):
                await anyio.lowlevel.checkpoint()
        out2 = await shell.run_turn(TurnStart(text='', automated=True))
        assert out2.outcome == 'completed', out2.error

    await shell.close('exit')

    records = shell.tasks.tool_records()
    assert [r.id for r in records] == ['dup', 'dup#1']
    assert [(r.status, r.outcome) for r in records] == [('finished', 'ok'), ('finished', 'ok')]
    bg_parts = _bg_result_parts(shell.session.messages)
    assert [str(p.content) for p in bg_parts] == ['result-first', 'result-second']


async def test_tool_records_preserves_failed_and_error_outcomes_across_inspector_refresh(tmp_path: Path) -> None:
    """Inspector refresh after a tool finishes and before `on_complete` runs must never stamp `'ok'`."""
    retry_started = asyncio.Event()
    boom_started = asyncio.Event()
    release = asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(
            isinstance(part, ToolReturnPart) for msg in messages if isinstance(msg, ModelRequest) for part in msg.parts
        ):
            yield 'bg-started'
            return
        yield {
            0: DeltaToolCall(name='retry_tool', json_args='{}', tool_call_id='call_retry'),
            1: DeltaToolCall(name='boom_tool', json_args='{}', tool_call_id='call_boom'),
        }

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def retry_tool() -> str:
        retry_started.set()
        await release.wait()
        raise ModelRetry('try again')

    @agent.tool_plain
    async def boom_tool() -> str:
        boom_started.set()
        await release.wait()
        raise RuntimeError('internal boom')

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    shell.shown_in(None)
    assert shell.tasks.calls is not None

    async with shell.process, agent:

        async def promote_all() -> None:
            await asyncio.wait_for(
                asyncio.gather(retry_started.wait(), boom_started.wait()), timeout=READINESS_WAIT_TIMEOUT
            )
            shell.tasks.background_all(shell.tasks.background_candidates())

        promoter = asyncio.create_task(promote_all())
        outcome = await shell.run_turn(TurnStart(text='run both'))
        assert outcome.outcome == 'completed', outcome.error
        await asyncio.wait_for(promoter, timeout=READINESS_WAIT_TIMEOUT)

        # Refresh `/tasks` records at the exact instant each `scoped.task` finishes, BEFORE `_on_tool_complete` runs.
        mid_refresh: list[list[tuple[str, str, str | None]]] = []
        entries = list(shell.tasks.calls._registry.entries.values())  # pyright: ignore[reportPrivateUsage]
        assert len(entries) == 2
        for entry in entries:
            entry.scoped.task.add_done_callback(
                lambda _: (
                    inspector_rows(shell.tasks),
                    mid_refresh.append([(r.id, r.status, r.outcome) for r in shell.tasks.tool_records()]),
                )
            )

        release.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while any(r.status == 'running' for r in shell.tasks.tool_records()):
                await anyio.lowlevel.checkpoint()

    await shell.close('exit')

    # Mid-window refresh never claimed `'ok'` before `_on_tool_complete` supplied the real outcomes.
    assert mid_refresh
    assert all(outcome != 'ok' for snapshot in mid_refresh for _, _, outcome in snapshot)
    by_id = {r.id: (r.status, r.outcome) for r in shell.tasks.tool_records()}
    assert by_id == {'call_retry': ('finished', 'failed'), 'call_boom': ('finished', 'error')}


async def test_close_and_switch_persist_pending_and_finished_detached_tool_outcomes_for_resume(tmp_path: Path) -> None:
    """Closing, forking, or reloading persists both finished-undelivered and cancelled-on-close tool outcomes."""
    fast_started = asyncio.Event()
    fast_release = asyncio.Event()
    hang_started = asyncio.Event()
    hang_cleaned = asyncio.Event()
    seen_after_resume: list[list[ModelMessage]] = []

    def _make_agent() -> Agent[None, str]:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
            user_texts = [
                str(part.content)
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, UserPromptPart)
            ]
            last_prompt = user_texts[-1] if user_texts else ''
            seen_return_ids = {
                part.tool_call_id
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, ToolReturnPart)
            }
            if last_prompt == 'check outcomes':
                seen_after_resume.append(list(messages))
                yield 'reviewed'
                return
            if last_prompt.startswith('start hang '):
                call_id = f'c_hang_{last_prompt.removeprefix("start hang ")}'
                if call_id in seen_return_ids:
                    yield 'bg-started'
                    return
                yield {0: DeltaToolCall(name='hang_tool', json_args='{}', tool_call_id=call_id)}
                return
            if 'c_fast' in seen_return_ids:
                yield 'bg-started'
                return
            yield {
                0: DeltaToolCall(name='fast_tool', json_args='{}', tool_call_id='c_fast'),
                1: DeltaToolCall(name='hang_tool', json_args='{}', tool_call_id='c_hang'),
            }

        agent = Agent(FunctionModel(stream_function=stream))

        @agent.tool_plain
        async def fast_tool() -> str:
            fast_started.set()
            await fast_release.wait()
            return 'fast-done'

        @agent.tool_plain
        async def hang_tool() -> str:
            hang_started.set()
            try:
                await asyncio.Event().wait()
                return 'unreachable'  # pragma: no cover
            finally:
                hang_cleaned.set()

        return agent

    db_path = tmp_path / 'config.db'

    def _make_shell(agent: Agent[None, str]) -> SessionRuntime[None, str]:
        shell = create_shell(
            agent,
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=io.StringIO(), force_terminal=False),
            settings=Settings(model=None, permissions='full', code_mode=False),
            store=SettingsStore(db_path),
            builtin_plugins=(),
            project=ProjectSettings(),
            workspace=tmp_path,
            load_plugins=False,
            signals=False,
        )
        shell.shown_in(None)
        return shell

    # 1. Close session while one Ctrl+B tool is finished-but-undelivered and another is still running.
    agent1 = _make_agent()
    shell1 = _make_shell(agent1)
    conv_1 = shell1.session.summary.id

    async with shell1.process, agent1:

        async def promote_both() -> None:
            await asyncio.wait_for(
                asyncio.gather(fast_started.wait(), hang_started.wait()), timeout=READINESS_WAIT_TIMEOUT
            )
            shell1.tasks.background_all(shell1.tasks.background_candidates())

        promoter = asyncio.create_task(promote_both())
        out1 = await shell1.run_turn(TurnStart(text='start both'))
        assert out1.outcome == 'completed', out1.error
        await asyncio.wait_for(promoter, timeout=READINESS_WAIT_TIMEOUT)

        # Let `fast_tool` settle into `_pending` (finished-but-undelivered), leaving `hang_tool` still running.
        fast_release.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not shell1.tasks.waiting(conv_1):
                await anyio.lowlevel.checkpoint()

    await shell1.close('exit')
    assert hang_cleaned.is_set()

    # 2. Resume in a fresh session: saved history already has both resolved outcomes, and the next request sees them.
    agent2 = _make_agent()
    shell2 = _make_shell(agent2)
    async with shell2.process, agent2:
        await shell2.session.resume(conv_1)
        restored_parts = _bg_result_parts(shell2.session.messages)
        assert [p.tool_call_id for p in restored_parts] == ['c_fast', 'c_hang']
        assert restored_parts[0].outcome is None and 'fast-done' in str(restored_parts[0].content)
        assert restored_parts[1].outcome == 'failed'
        assert 'cancelled because the session closed' in str(restored_parts[1].content)

        out_check = await shell2.run_turn(TurnStart(text='check outcomes'))
        assert out_check.outcome == 'completed', out_check.error
        req_str = str(seen_after_resume[-1])
        assert 'fast-done' in req_str
        assert 'cancelled because the session closed' in req_str

        # 3. Reloading the same conversation ID (`resume(self.summary.id)`) and `fork()` also flush running tools.
        hang_started.clear()
        hang_cleaned.clear()

        async def promote_hang() -> None:
            await asyncio.wait_for(hang_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            shell2.tasks.promote()

        p_reload = asyncio.create_task(promote_hang())
        assert (await shell2.run_turn(TurnStart(text='start hang 2'))).outcome == 'completed'
        await asyncio.wait_for(p_reload, timeout=READINESS_WAIT_TIMEOUT)
        await shell2.session.resume(conv_1)
        assert hang_cleaned.is_set()
        assert any(
            p.tool_call_id == 'c_hang_2' and 'cancelled because the session closed' in str(p.content)
            for p in _bg_result_parts(shell2.session.messages)
        )

        hang_started.clear()
        hang_cleaned.clear()
        p_fork = asyncio.create_task(promote_hang())
        assert (await shell2.run_turn(TurnStart(text='start hang 3'))).outcome == 'completed'
        await asyncio.wait_for(p_fork, timeout=READINESS_WAIT_TIMEOUT)
        forked_summary = await shell2.session.fork()
        assert hang_cleaned.is_set()
        assert forked_summary.id != conv_1
        assert any(
            p.tool_call_id == 'c_hang_3' and 'cancelled because the session closed' in str(p.content)
            for p in _bg_result_parts(shell2.session.messages)
        )

        # Flushing when history was cleared in memory returns False without writing a lone request.
        shell2.session.replace_messages([])
        assert await shell2.session.flush_background_tools() is False

    await shell2.close('exit')

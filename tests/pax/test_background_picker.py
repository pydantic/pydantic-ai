"""Ctrl+B tool backgrounding, mixed task/tool picker, and interactive-only `BackgroundTools` wiring."""

import asyncio
import io
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Literal

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from termflow.tui.keys import Key
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.background_tools import BackgroundTools, RunningCall, RunningCalls
from pydantic_ai_harness.sub_agents import DelegationTask
from pydantic_ai_pax.app import open_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, SessionStart, TurnStart, prepare_plugin
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.runtime.session import agent_capabilities
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.tasks import BackgroundCandidate, PickerRequest, Tasks
from pydantic_ai_pax.ui.menus.background_picker import BACKGROUND_ALL, build_background_menu, open_background_picker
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

    def __init__(self, entries: list[tuple[str, str, bool]] | None = None, *, accept: bool = True) -> None:
        super().__init__()
        self.entries: list[tuple[str, str, bool]] = list(entries or [])
        self.accept = accept
        self.requested: list[str] = []

    def live(self) -> tuple[RunningCall, ...]:
        return tuple(RunningCall(cid, name, bg) for cid, name, bg in self.entries)

    def background(self, call: RunningCall) -> bool:
        self.requested.append(call.call_id)
        if not self.accept:
            return False
        for idx, (cid, name, bg) in enumerate(self.entries):
            if cid == call.call_id and not bg:
                self.entries[idx] = (cid, name, True)
                return True
        return False


def _tasks_with(calls: RunningCalls | None = None, *, request_picker: bool | None = None) -> tuple[Tasks, list[bool]]:
    picker_calls: list[bool] = []

    def req() -> PickerRequest:
        picker_calls.append(True)
        return 'opened' if request_picker else 'unavailable'

    ui = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: 'root',
        directory=None,
        calls=calls,
        request_picker=None if request_picker is None else req,
    )
    return ui, picker_calls


async def test_coder_plugin_attaches_background_tools_only_when_interactive(tmp_path: Path) -> None:
    calls = RunningCalls()
    coder_decl = PluginSettings(
        id='coder', factory='pydantic_ai_pax.builtin_plugins.coder', settings={'repo_context': False}
    )

    # Interactive loader (`can_wake=True` + `running_calls` provided): `BackgroundTools(calls=calls)` is bound.
    interactive_loader = SessionPlugins[None](
        store=SettingsStore(tmp_path / 'interactive.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent()),
        builtin=[coder_decl],
        wake=lambda: True,
        can_wake=lambda: True,
        running_calls=lambda: calls,
        workspace=lambda: tmp_path,
    )
    await interactive_loader.load('coder', reason='startup')
    bg_calls = [cap.calls for cap in interactive_loader.run_capabilities() if isinstance(cap, BackgroundTools)]
    assert bg_calls == [calls]
    await interactive_loader.close('exit')

    # Non-interactive loader (`can_wake=False` or headless `can_wake=None`): no `BackgroundTools`.
    headless_loader = SessionPlugins[None](
        store=SettingsStore(tmp_path / 'headless.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent()),
        builtin=[coder_decl],
        workspace=lambda: tmp_path,
    )
    await headless_loader.load('coder', reason='startup')
    assert not any(isinstance(cap, BackgroundTools) for cap in headless_loader.run_capabilities())
    await headless_loader.close('exit')

    # Standalone `PluginHost` without `SessionPlugins`: no `BackgroundTools`.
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

    # A single foreground tool that raced with completion returns the idle notice.
    raced_calls = _StubCalls([('c2', 'run_command', False)], accept=False)
    ui_raced, _ = _tasks_with(raced_calls)
    assert ui_raced.promote() == 'No foreground tasks. /tasks opens the task inspector.'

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
    calls = _StubCalls([('call1234abcd', 'run_command', False)])
    ui, _ = _tasks_with(calls)

    with theme.use(lambda: 'default'):
        # Single foreground tool, no tasks: shows Ctrl+B hint naming the tool.
        rows = ui.rows('*')
        assert len(rows) == 1
        assert 'Ctrl+B' in rows[0] and 'run_command' in rows[0]
        assert '/tasks' not in rows[0]

        # Two foreground tools, no tasks: shows generic Ctrl+B hint.
        calls.entries.append(('call5678efgh', 'run_code', False))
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
        rows_mixed = ui.rows('*')
        assert '/tasks' in rows_mixed[-1] and 'Ctrl+B' in rows_mixed[-1]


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
    assert ui_all.background_candidate(stale_tool) == 'No foreground tasks. /tasks opens the task inspector.'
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
    # Bind `BackgroundTools(calls=shell.tasks.calls)` on the agent as `CoderPlugin` does in an interactive session.
    shell.plugins = (BackgroundTools(calls=shell.tasks.calls),)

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
    shell.plugins = (BackgroundTools(calls=shell.tasks.calls),)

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
                assert RunningCall('call_a', 'slow_a', True) in shell.tasks.calls.live()
                assert RunningCall('call_b', 'slow_b', False) in shell.tasks.calls.live()
            else:
                assert all(not call.backgrounded for call in shell.tasks.calls.live())

            release_tools.set()
            outcome = await asyncio.wait_for(turn_task, timeout=READINESS_WAIT_TIMEOUT)
            assert outcome.outcome == 'completed', outcome.error
            if key == Key.ESCAPE:
                assert editor.notice == ''
                assert all(not notice for notice in notices_painted)


async def test_create_shell_interactive_vs_headless_coder_background_tools(tmp_path: Path) -> None:
    coder_decl = PluginSettings(
        id='coder', factory='pydantic_ai_pax.builtin_plugins.coder', settings={'repo_context': False}
    )

    # Interactive TTY shell (`headless=False`, `force_terminal=True`): `coder` binds `BackgroundTools(calls=...)`.
    interactive_shell = create_shell(
        Agent(),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'int.db'),
        builtin_plugins=(coder_decl,),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=False,
    )
    await interactive_shell.loader.load('coder', reason='startup')
    assert [cap.calls for cap in interactive_shell.loader.run_capabilities() if isinstance(cap, BackgroundTools)] == [
        interactive_shell.tasks.calls
    ]
    await interactive_shell.close('exit')

    # Non-TTY line-mode shell (`force_terminal=False`): `can_wake` is False, so no `BackgroundTools`.
    line_shell = create_shell(
        Agent(),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'line.db'),
        builtin_plugins=(coder_decl,),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=False,
    )
    await line_shell.loader.load('coder', reason='startup')
    assert line_shell.can_wake is False
    assert line_shell.loader.live_session.running_calls is None
    assert not any(isinstance(cap, BackgroundTools) for cap in line_shell.loader.run_capabilities())
    await line_shell.close('exit')

    # Headless shell (`headless=True`): `coder` binds no `BackgroundTools` and `running_calls` is None.
    headless_shell = create_shell(
        Agent(),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'head.db'),
        builtin_plugins=(coder_decl,),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=True,
    )
    await headless_shell.loader.load('coder', reason='startup')
    assert headless_shell.loader.live_session.running_calls is None
    assert not any(isinstance(cap, BackgroundTools) for cap in headless_shell.loader.run_capabilities())
    await headless_shell.close('exit')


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
    shell.plugins = (BackgroundTools(calls=shell.tasks.calls),)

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
        run_task = asyncio.create_task(agent.run('start'))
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
        assert calls.live() == (RunningCall('dup', 'dup_tool', False),)
        assert 'No foreground tasks' in message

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
    calls = _StubCalls([(dirty_id, dirty_name, False), ('other-id', 'ok_tool', True)])
    ui, _ = _tasks_with(calls=calls)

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

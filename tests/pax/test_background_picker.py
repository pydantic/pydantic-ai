"""Ctrl+B tool backgrounding, mixed task/tool picker, and interactive-only `BackgroundTools` wiring.

Not VCR tests: they drive the local terminal UI, shell runtime, and `Tasks` with `FunctionModel` and make no provider
request.
"""

import asyncio
import io
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Literal, Self

import anyio.lowlevel
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from termflow.tui.keys import Key
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, FunctionToolset, ToolAnnotations
from pydantic_ai.capabilities import AbstractCapability, Capability, CombinedCapability, Hooks
from pydantic_ai.exceptions import ApprovalRequired, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, RunContext, ToolDefinition
from pydantic_ai_harness.background_tools import (
    BackgroundToolResultPart,
    BackgroundTools,
    RunningCall,
    RunningCalls,
)
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_harness.sub_agents import DelegationTask, SubAgents
from pydantic_ai_pax.app import create_stock_agent, open_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, TurnStart, prepare_plugin
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.tasks import (
    TOOL_HINT_DELAY,
    BackgroundCandidate,
    Tasks,
)
from pydantic_ai_pax.ui.menus.background_picker import BACKGROUND_ALL, build_background_menu, open_background_picker
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.live_tools import bg_result_parts, live_tools, tasks_with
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


def _walk(capabilities: Iterable[AbstractCapability[None]]) -> Iterator[AbstractCapability[None]]:
    """Every capability under `capabilities`, descending into combined groups (an agent's root is always one)."""
    for capability in capabilities:
        yield capability
        if isinstance(capability, CombinedCapability):
            yield from _walk(capability.capabilities)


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
        assert not any(isinstance(cap, BackgroundTools) for cap in _walk([stock_agent.root_capability]))


async def test_background_picker_menu_and_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    # Empty candidates -> notice without opening a menu.
    empty_ui, _ = tasks_with(RunningCalls())
    assert await open_background_picker(empty_ui) == 'No foreground tasks. /tasks opens the task inspector.'

    # Single candidate left -> backgrounds directly without opening menu.
    async with live_tools(('solo1234', 'run_command')) as (solo_calls, _):
        single_ui, _ = tasks_with(solo_calls)
        assert await open_background_picker(single_ui) == 'Moved `run_command` to background.'

    # Render menu with mixed task + tool candidates and preview.
    started = asyncio.Event()

    async def child(record: DelegationTask) -> str:
        started.set()
        await asyncio.Event().wait()
        return 'unreachable'  # pragma: no cover

    async with live_tools(('c1111111', 'run_command'), ('c2222222', 'run_code')) as (calls, _):
        ui, _ = tasks_with(calls)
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
            assert all(not c.backgrounded for c in calls.live())

            # Pick a single tool call.
            pick_tool = Script(lists=[pick(candidates[1])], choices=[], texts=[])
            assert await open_background_picker(ui, runners=pick_tool.runners) == 'Moved `run_command` to background.'
            assert {c.call_id: c.backgrounded for c in calls.live()} == {'c1111111': True, 'c2222222': False}

            # Remaining: 1 task + 1 tool -> pick the task.
            remaining = ui.background_candidates()
            assert len(remaining) == 2
            pick_task = Script(lists=[pick(remaining[0])], choices=[], texts=[])
            msg = await open_background_picker(ui, runners=pick_task.runners)
            assert msg.startswith('Moved task worker [') and '/tasks to inspect.' in msg
            assert 'not a result' in await pending

    # Test `BACKGROUND_ALL` selection across multiple tools.
    async with live_tools(('a1', 'run_command'), ('a2', 'run_code')) as (calls_all, _):
        ui_all, _ = tasks_with(calls_all)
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
    ui_tasks_only, _ = tasks_with(None)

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
    assert shell.tasks.calls is not None
    assert shell.tasks.request_picker is not None
    assert shell.tasks.request_picker() == 'unavailable'
    # Outside an active turn the picker cannot open, so `promote()` falls back to backgrounding both foreground tools.
    async with live_tools(
        ('c1', 'run_command'),
        ('c2', 'run_code'),
        calls=shell.tasks.calls,
        conversation_id=shell.session.summary.id,
    ):
        assert shell.tasks.promote() == 'Moved `run_command`, `run_code` to background.'
        assert all(call.backgrounded for call in shell.tasks.calls.live(conversation_id=shell.session.summary.id))
    await shell.close('exit')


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
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    assert shell.terminal is not None
    assert shell.tasks.calls is not None

    notices_painted: list[str] = []
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        async with shell.process, agent:
            drive_task = asyncio.create_task(shell.terminal.drive(shell))
            shell.send_input('run both')
            await asyncio.wait_for(asyncio.gather(a_started.wait(), b_started.wait()), timeout=READINESS_WAIT_TIMEOUT)
            editor = shell.terminal.editor
            assert editor is not None
            real_paint = editor.paint

            def spy_paint() -> None:
                notices_painted.append(editor.notice)
                real_paint()
                if editor.notice:
                    notice_painted.set()

            monkeypatch.setattr(editor, 'paint', spy_paint)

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
            await _wait_for_condition(shell, lambda: shell.idle)
            if key == Key.ESCAPE:
                assert editor.notice == ''
                assert all(not notice for notice in notices_painted)
            shell.send_input('/exit')
            assert await asyncio.wait_for(drive_task, timeout=READINESS_WAIT_TIMEOUT) == 'exit'
    await shell.close('exit')


def _collect_turn_returns(messages: list[ModelMessage]) -> tuple[dict[str, object], bool]:
    returns: dict[str, object] = {}
    saw_bg_followup = False
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    returns[part.tool_name] = part.content
                elif '<pyai:data kind="background_tools.tool_result" tool_name="slow_tool"' in str(part):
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
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    assert shell.terminal is not None
    assert shell.tasks.calls is not None

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        async with shell.process, agent:
            drive_task = asyncio.create_task(shell.terminal.drive(shell))
            shell.send_input('run both')
            await asyncio.wait_for(both_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            editor = shell.terminal.editor
            assert editor is not None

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
            await _wait_for_condition(shell, lambda: shell.idle)
            shell.send_input('/exit')
            assert await asyncio.wait_for(drive_task, timeout=READINESS_WAIT_TIMEOUT) == 'exit'
    await shell.close('exit')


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
    ui, _ = tasks_with(calls=calls)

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
    async with live_tools(('t1', 'run_command')) as (calls, _):
        ui, _ = tasks_with(calls=calls)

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
            kind='task',
            id=already_bg.id,
            name='worker',
            label='Task: worker',
            detail='',
            generation=already_bg.generation,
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


async def test_tool_call_id_and_name_control_bytes_are_escaped_in_picker_and_panel() -> None:
    dirty_id = '\x1b[31mc\n\x07d123456'
    dirty_name = 'run\x1b[2J\ncmd\t'
    now = [0.0]
    async with (
        live_tools((dirty_id, dirty_name)) as (calls, _),
        live_tools(('other-id', 'ok_tool'), calls=calls, background=True),
    ):
        ui, _ = tasks_with(calls=calls, clock=lambda: now[0])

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


def _saw_bg_tool_result(messages: list[ModelMessage], tool_name: str) -> bool:
    needle = f'<pyai:data kind="background_tools.tool_result" tool_name="{tool_name}"'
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
        assert bg_result_parts(shell.session.messages) == []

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
    bg_parts = bg_result_parts(shell.session.messages)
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
        assert bg_result_parts(shell.session.messages) == []

        # Resume conv_1 -> restored history already contains the cancelled outcome, and next request sees it.
        await shell.session.resume(conv_1)
        assert shell.tasks.waiting(conv_1) is False
        resumed_parts = bg_result_parts(shell.session.messages)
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
    closed_parts = bg_result_parts(shell.session.messages)
    assert any(
        p.tool_call_id == 'call_close'
        and p.outcome == 'failed'
        and 'cancelled because the session closed' in str(p.content)
        for p in closed_parts
    )


async def test_detached_tool_reports_public_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise detached-tool delivery, requeue, wake, clear, nested-run, and drain edge cases via public APIs."""
    wakes: list[str] = []
    can_wake_flag = [True]
    ui = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: 'c1',
        directory=None,
        detach_tools=True,
        can_wake=lambda: can_wake_flag[0],
        wake_session=lambda: wakes.append('woke'),
    )
    assert ui.calls is not None

    async def _finish_detached(call_id: str, *, conversation_id: str = 'c1') -> None:
        assert ui.calls is not None
        async with live_tools((call_id, 'slow'), calls=ui.calls, conversation_id=conversation_id, background=True) as (
            _,
            release,
        ):
            release.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while ui.calls.live(conversation_id=conversation_id):
                    await anyio.lowlevel.checkpoint()

    async def _ok_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'ok'

    # 1. `wake_if_waiting` is a no-op when empty; completions for another conversation or while `can_wake` is False do
    #    not wake, and `wake_if_waiting` wakes once `can_wake` turns back on.
    ui.wake_if_waiting()
    assert wakes == []
    await _finish_detached('call-other', conversation_id='other')
    assert wakes == []
    can_wake_flag[0] = False
    await _finish_detached('call-q1')
    assert wakes == []
    assert ui.waiting('c1') is True
    can_wake_flag[0] = True
    ui.wake_if_waiting()
    assert wakes == ['woke']

    # 2. A run whose `ctx.enqueue` raises `UserError` keeps the completion pending without waking.
    def _refuse_enqueue(self: RunContext[object], *args: object, **kwargs: object) -> str:
        raise UserError('run ended')

    plain_agent = Agent(FunctionModel(stream_function=_ok_stream), capabilities=[ui.tool_reports()])
    with monkeypatch.context() as patch:
        patch.setattr(RunContext, 'enqueue', _refuse_enqueue)
        assert (await plain_agent.run('hi', conversation_id='c1')).output == 'ok'
    assert ui.waiting('c1') is True
    assert len(wakes) == 1

    # 3. A failed run re-queues its unacknowledged in-flight completion without waking.
    async def _fail_before_run(ctx: RunContext[None]) -> None:
        raise RuntimeError('boom')

    failing_agent = Agent(
        FunctionModel(stream_function=_ok_stream),
        capabilities=[ui.tool_reports(), Hooks(before_run=_fail_before_run)],
    )
    with pytest.raises(RuntimeError, match='boom'):
        await failing_agent.run('hi', conversation_id='c1')
    assert ui.waiting('c1') is True
    assert len(wakes) == 1

    # 4. Nested runs sharing `ui.tool_reports()` on the same conversation keep outer in-flight items intact until outer
    #    delivers, and unrelated `ctx.enqueue` events are ignored cleanly by `BackgroundToolReports.delivered`.
    inner_agent = Agent(FunctionModel(stream_function=_ok_stream), capabilities=[ui.tool_reports()])

    async def _run_nested_and_unrelated(ctx: RunContext[None]) -> None:
        assert (await inner_agent.run('inner', conversation_id='c1')).output == 'ok'
        assert ui.waiting('c1') is False
        ctx.enqueue('unrelated-note')

    nested_agent = Agent(
        FunctionModel(stream_function=_ok_stream),
        capabilities=[ui.tool_reports(), Hooks(before_run=_run_nested_and_unrelated)],
    )
    nested_res = await nested_agent.run('outer', conversation_id='c1')
    assert nested_res.output == 'ok'
    assert [p.tool_call_id for p in bg_result_parts(nested_res.all_messages())] == ['call-q1']
    assert ui.waiting('c1') is False

    # 5. Clearing an unrelated conversation keeps an active run's in-flight completion, which still reaches the model;
    #    clearing the active conversation dequeues it before the model sees it.
    await _finish_detached('call-keep')
    assert ui.waiting('c1') is True

    async def _clear_other_during_run(ctx: RunContext[None]) -> None:
        await ui.clear_tools(conversation_id='other')

    keeping_agent = Agent(
        FunctionModel(stream_function=_ok_stream),
        capabilities=[ui.tool_reports(), Hooks(before_run=_clear_other_during_run)],
    )
    kept_res = await keeping_agent.run('hi', conversation_id='c1')
    assert [p.tool_call_id for p in bg_result_parts(kept_res.all_messages())] == ['call-keep']
    assert ui.waiting('c1') is False

    await _finish_detached('call-clear')
    assert ui.waiting('c1') is True

    async def _clear_during_run(ctx: RunContext[None]) -> None:
        await ui.clear_tools(conversation_id='c1')

    clearing_agent = Agent(
        FunctionModel(stream_function=_ok_stream),
        capabilities=[ui.tool_reports(), Hooks(before_run=_clear_during_run)],
    )
    cleared_res = await clearing_agent.run('hi', conversation_id='c1')
    assert bg_result_parts(cleared_res.all_messages()) == []
    assert ui.waiting('c1') is False

    # 6. A detached tool finishing mid-turn while a run pauses for `DeferredToolRequests` is not drained into the
    #    paused response and wakes once the paused run exits.
    wakes_before_pause = len(wakes)
    async with live_tools(('call-pause', 'slow'), calls=ui.calls, conversation_id='c1', background=True) as (
        _,
        pause_release,
    ):

        async def _pause_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
            pause_release.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while not ui.waiting('c1'):
                    await anyio.lowlevel.checkpoint()
            # No wake fired while the paused run held the conversation's receiver.
            assert len(wakes) == wakes_before_pause
            yield {0: DeltaToolCall(name='need_approval', json_args='{}', tool_call_id='a1')}

        pause_agent = Agent(
            FunctionModel(stream_function=_pause_stream),
            output_type=[str, DeferredToolRequests],
            capabilities=[ui.tool_reports()],
        )

        @pause_agent.tool_plain(requires_approval=True)
        def need_approval() -> str:
            return 'approved'  # pragma: no cover

        res_pause = await pause_agent.run('pause', conversation_id='c1')
        assert isinstance(res_pause.output, DeferredToolRequests)

    assert len(wakes) == wakes_before_pause + 1
    assert ui.waiting('c1') is True

    # 7. `draining_tools` commits only the completions it yielded, preserving any newer arrival recorded during yield.
    async with ui.draining_tools('closed') as drained:
        assert [p.tool_call_id for p in drained] == ['call-pause']
        await _finish_detached('call-newer')
    assert ui.waiting('c1') is True
    async with ui.draining_tools('closed') as drained_newer:
        assert [p.tool_call_id for p in drained_newer] == ['call-newer']
    assert ui.waiting('c1') is False

    await ui.aclose_tools()
    # `aclose_tools`/`clear_tools`/`draining_tools` when `calls` is None are no-ops.
    ui_no_calls, _ = tasks_with(None)
    async with ui_no_calls.draining_tools('closed') as drained_empty:
        assert drained_empty == []
    await ui_no_calls.aclose_tools()
    await ui_no_calls.clear_tools(conversation_id='c1')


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
    bg_parts = bg_result_parts(shell.session.messages)
    assert [str(p.content) for p in bg_parts] == ['result-first', 'result-second']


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
                if isinstance(part, UserPromptPart) and not str(part.content).startswith('<system>')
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
        restored_parts = bg_result_parts(shell2.session.messages)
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
            for p in bg_result_parts(shell2.session.messages)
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
            for p in bg_result_parts(shell2.session.messages)
        )

        # Flushing with a backgrounded call still pending after the history was cleared in memory returns False
        # without writing a lone result request (`fork()` above already flushed, so start a fresh call).
        hang_started.clear()
        hang_cleaned.clear()
        p_clear = asyncio.create_task(promote_hang())
        assert (await shell2.run_turn(TurnStart(text='start hang 4'))).outcome == 'completed'
        await asyncio.wait_for(p_clear, timeout=READINESS_WAIT_TIMEOUT)
        assert shell2.tasks.calls is not None
        assert [call.tool_name for call in shell2.tasks.calls.live() if call.backgrounded] == ['hang_tool']
        shell2.session.replace_messages([])
        assert await shell2.session.flush_background_tools() is False
        assert hang_cleaned.is_set()
        assert shell2.session.messages == []

    await shell2.close('exit')


async def test_flush_background_tools_retains_outcomes_when_persistence_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `_persist_messages` fails, detached tool outcomes remain pending and persist on retry."""
    fast_started = asyncio.Event()
    fast_release = asyncio.Event()
    hang_started = asyncio.Event()
    hang_cleaned = asyncio.Event()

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
        if last_prompt == 'fork hang':
            if 'c_hang_fork' in seen_return_ids:
                yield 'bg-started'
                return
            yield {0: DeltaToolCall(name='hang_tool', json_args='{}', tool_call_id='c_hang_fork')}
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
    conv_1 = shell.session.summary.id
    assert shell.session.conversations is not None
    real_save = shell.session.conversations.save
    fail_next = False

    async def flaky_save(*, summary: ConversationSummary, messages: Sequence[ModelMessage]) -> ConversationSummary:
        nonlocal fail_next
        if fail_next:
            fail_next = False
            raise OSError('disk full')
        return await real_save(summary=summary, messages=messages)

    monkeypatch.setattr(shell.session.conversations, 'save', flaky_save)

    async with shell.process, agent:

        async def promote_both() -> None:
            await asyncio.wait_for(
                asyncio.gather(fast_started.wait(), hang_started.wait()), timeout=READINESS_WAIT_TIMEOUT
            )
            shell.tasks.background_all(shell.tasks.background_candidates())

        promoter = asyncio.create_task(promote_both())
        out1 = await shell.run_turn(TurnStart(text='start both'))
        assert out1.outcome == 'completed', out1.error
        await asyncio.wait_for(promoter, timeout=READINESS_WAIT_TIMEOUT)

        # Let `fast_tool` settle into `_pending`, leaving `hang_tool` running.
        fast_release.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not shell.tasks.waiting(conv_1):
                await anyio.lowlevel.checkpoint()

        # First `clear()` fails while persisting -> outcomes stay pending (not marked delivered).
        fail_next = True
        with pytest.raises(OSError, match='disk full'):
            await shell.session.clear()
        assert shell.session.summary.id == conv_1
        assert hang_cleaned.is_set()
        assert shell.tasks.waiting(conv_1) is True
        assert bg_result_parts(shell.session.messages) == []

        # Retrying `clear()` succeeds and writes both outcomes into `conv_1`'s saved history.
        await shell.session.clear()
        assert shell.session.summary.id != conv_1
        assert shell.tasks.waiting(conv_1) is False

        await shell.session.resume(conv_1)
        restored = bg_result_parts(shell.session.messages)
        assert [p.tool_call_id for p in restored] == ['c_fast', 'c_hang']
        assert restored[0].outcome is None and 'fast-done' in str(restored[0].content)
        assert restored[1].outcome == 'failed' and 'cancelled because the session closed' in str(restored[1].content)

        # Same guarantee on `fork()`: a persistence failure retains the pending outcome for the retry.
        hang_started.clear()
        hang_cleaned.clear()

        async def promote_hang() -> None:
            await asyncio.wait_for(hang_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            shell.tasks.promote()

        p_fork = asyncio.create_task(promote_hang())
        assert (await shell.run_turn(TurnStart(text='fork hang'))).outcome == 'completed'
        await asyncio.wait_for(p_fork, timeout=READINESS_WAIT_TIMEOUT)

        fail_next = True
        with pytest.raises(OSError, match='disk full'):
            await shell.session.fork()
        assert shell.session.summary.id == conv_1
        assert hang_cleaned.is_set()
        assert shell.tasks.waiting(conv_1) is True

        forked = await shell.session.fork()
        assert forked.id != conv_1
        assert shell.tasks.waiting(conv_1) is False
        assert any(
            p.tool_call_id == 'c_hang_fork' and 'cancelled because the session closed' in str(p.content)
            for p in bg_result_parts(shell.session.messages)
        )

    await shell.close('exit')


async def test_ctrl_b_detached_call_on_run_entered_toolset_delivers_failure_after_turn_ends(tmp_path: Path) -> None:
    """When Ctrl+B detaches a tool on a run-entered toolset, turn-end teardown failure reaches `/tasks` and history."""

    class _RunScopedToolset(FunctionToolset[None]):
        def __init__(self) -> None:
            super().__init__()
            self.closed = asyncio.Event()

        async def __aenter__(self) -> Self:
            self.closed.clear()
            return self

        async def __aexit__(self, *args: object) -> bool | None:
            self.closed.set()
            return None

    toolset = _RunScopedToolset()
    started = asyncio.Event()
    release = asyncio.Event()

    @toolset.tool_plain
    async def query_resource() -> str:
        started.set()
        await toolset.closed.wait()
        await release.wait()
        raise RuntimeError('session closed')

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if _saw_bg_tool_result(messages, 'query_resource'):
            yield 'saw-failure'
            return
        if any(
            isinstance(part, ToolReturnPart) for msg in messages if isinstance(msg, ModelRequest) for part in msg.parts
        ):
            yield 'bg-started'
            return
        yield {0: DeltaToolCall(name='query_resource', json_args='{}', tool_call_id='c_scoped')}

    agent = Agent(FunctionModel(stream_function=stream))
    shell = create_shell(
        agent,
        deps=None,
        plugins=(Capability[None](toolsets=[toolset]),),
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

    async with shell.process, agent:

        async def promote() -> str:
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            return shell.tasks.promote()

        promoter = asyncio.create_task(promote())
        out1 = await shell.run_turn(TurnStart(text='query'))
        assert out1.outcome == 'completed', out1.error
        assert (
            await asyncio.wait_for(promoter, timeout=READINESS_WAIT_TIMEOUT) == 'Moved `query_resource` to background.'
        )
        assert toolset.closed.is_set()
        assert shell.tasks.waiting(cid) is False
        release.set()

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not shell.tasks.waiting(cid):
                await anyio.lowlevel.checkpoint()
        [record] = shell.tasks.tool_records()
        assert (record.status, record.outcome) == ('finished', 'error')

        out2 = await shell.run_turn(TurnStart(text='', automated=True))
        assert out2.outcome == 'completed', out2.error

    await shell.close('exit')

    [bg_part] = bg_result_parts(shell.session.messages)
    assert bg_part.tool_call_id == 'c_scoped'
    assert bg_part.outcome == 'failed'
    assert bg_part.content == 'Tool failed with RuntimeError.'
    assert shell.tasks.waiting(cid) is False


async def test_pax_tasks_hides_hint_and_candidates_while_before_tool_execute_awaits() -> None:
    """Pax `Tasks.rows()` / `background_candidates()` / `promote()` ignore calls still in `before_tool_execute`."""
    # Case 1: hook awaits longer than `TOOL_HINT_DELAY`, then allows execution -> hint and candidate appear only after.
    calls = RunningCalls()
    now = 0.0
    ui, _ = tasks_with(calls, clock=lambda: now)
    hook_entered = asyncio.Event()
    hook_release = asyncio.Event()
    tool_started = asyncio.Event()
    tool_release = asyncio.Event()

    class _AllowGate(AbstractCapability[None]):
        async def before_tool_execute(
            self,
            ctx: RunContext[None],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, object],
        ) -> dict[str, object]:
            hook_entered.set()
            await hook_release.wait()
            return args

    def model_allow(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(
            isinstance(part, ToolReturnPart) for msg in messages if isinstance(msg, ModelRequest) for part in msg.parts
        ):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='guarded_tool', args='{}', tool_call_id='c_pax_allow')])

    agent = Agent(
        FunctionModel(model_allow),
        deps_type=type(None),
        capabilities=[_AllowGate(), BackgroundTools(tools=[], model_facing=False, calls=calls)],
    )

    @agent.tool_plain
    async def guarded_tool() -> str:
        tool_started.set()
        await tool_release.wait()
        return 'ok'

    run_task = asyncio.create_task(agent.run('go', conversation_id='root'))
    await asyncio.wait_for(hook_entered.wait(), timeout=READINESS_WAIT_TIMEOUT)
    # Even past `TOOL_HINT_DELAY`, no hint or candidate appears while `before_tool_execute` awaits.
    assert ui.rows('⠋') == ()
    now = TOOL_HINT_DELAY + 1.0
    assert ui.rows('⠋') == ()
    assert ui.background_candidates() == ()
    assert ui.promote() == 'No foreground tasks. /tasks opens the task inspector.'

    hook_release.set()
    await asyncio.wait_for(tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
    assert [candidate.name for candidate in ui.background_candidates()] == ['guarded_tool']
    # Hint timer begins once the tool body is actually running.
    now = 10.0
    assert ui.rows('⠋') == ()
    now = 10.0 + TOOL_HINT_DELAY
    hint_rows = ui.rows('⠋')
    assert len(hint_rows) == 1 and 'Ctrl+B' in hint_rows[0]
    assert ui.promote() == 'Moved `guarded_tool` to background.'

    tool_release.set()
    result = await asyncio.wait_for(run_task, timeout=READINESS_WAIT_TIMEOUT)
    assert result.output == 'done'
    assert ui.rows('⠋') == ()
    assert ui.background_candidates() == ()

    # Case 2: hook awaits then raises `ApprovalRequired` -> never shown, defers cleanly.
    calls2 = RunningCalls()
    now2 = 0.0
    ui2, _ = tasks_with(calls2, clock=lambda: now2)
    hook_entered2 = asyncio.Event()
    hook_release2 = asyncio.Event()

    class _DeferGate(AbstractCapability[None]):
        async def before_tool_execute(
            self,
            ctx: RunContext[None],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, object],
        ) -> dict[str, object]:
            hook_entered2.set()
            await hook_release2.wait()
            raise ApprovalRequired()

    def model_defer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(tool_name='needs_approval', args='{}', tool_call_id='c_pax_app')])

    agent2 = Agent(
        FunctionModel(model_defer),
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[_DeferGate(), BackgroundTools(tools=[], model_facing=False, calls=calls2)],
    )

    @agent2.tool_plain
    async def needs_approval() -> str:
        return 'unreachable'  # pragma: no cover

    run_task2 = asyncio.create_task(agent2.run('go', conversation_id='root'))
    await asyncio.wait_for(hook_entered2.wait(), timeout=READINESS_WAIT_TIMEOUT)
    assert ui2.rows('⠋') == ()
    now2 = TOOL_HINT_DELAY + 1.0
    assert ui2.rows('⠋') == ()
    assert ui2.background_candidates() == ()
    assert ui2.promote() == 'No foreground tasks. /tasks opens the task inspector.'

    hook_release2.set()
    result2 = await asyncio.wait_for(run_task2, timeout=READINESS_WAIT_TIMEOUT)
    assert isinstance(result2.output, DeferredToolRequests)
    assert [call.tool_call_id for call in result2.output.approvals] == ['c_pax_app']
    assert ui2.rows('⠋') == ()
    assert ui2.background_candidates() == ()

"""Task rendering, live inspection, and stock-agent integration.

Not VCR tests: they drive local task state with `FunctionModel` and make no provider request.
"""

import asyncio
import io
import json
import logging
import re
import threading
import time
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal
from unittest.mock import Mock

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from pydantic import TypeAdapter
from rich.console import Console
from rich.text import Text
from termflow.live import LiveApp

from pydantic_ai import Agent, AgentRunResult, AgentStreamEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextContent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, SqliteSessionStore
from pydantic_ai_harness.sub_agents import (
    DelegationFinishedEvent,
    DelegationStartedEvent,
    DelegationTask,
    DelegationTaskEvent,
    SubAgent,
    SubAgents,
    TaskControl,
    TaskQuestionAskedEvent,
    is_task_report,
)
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.builtin_plugins.web.protocol import history_items
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime import session_runtime
from pydantic_ai_pax.runtime.sandbox_calls import DelegationToolCallEvent
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.tasks import Status, TaskPresentation, TaskRouter, Tasks, task_row, task_tree
from pydantic_ai_pax.ui.menus.task_view import open_tasks, task_rows, transcript_blocks
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.prompt.terminal import Terminal
from pydantic_ai_pax.ui.rendering.history import turn_starts
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.sub_agents._sent import sent_texts
from tests.pax.live_script import press
from tests.pax.live_tools import live_tools, tasks_with
from tests.pax.test_forks import Model as ForkModel, shell_for


def task(*, task_id: str = 'a' * 32, parent_id: str | None = None, conversation_id: str = 'root') -> DelegationTask:
    return DelegationTask(
        id=task_id, parent_id=parent_id, agent_name='worker', prompt='inspect', conversation_id=conversation_id
    )


def test_panel_tree_and_completion_retention() -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    parent, child = task(), task(task_id='b' * 32, parent_id='a' * 32)
    ui.owner.records = {parent.id: parent, child.id: child}
    assert [(depth, record.id) for depth, record in task_tree(ui.records())] == [(0, parent.id), (1, child.id)]
    assert '1 descendants' in '\n'.join(ui.rows('*'))
    child.status, child.outcome, child.finished_at = 'finished', 'ok', time.time()
    assert '[bbbbbbbb]' not in '\n'.join(ui.rows('*'))
    child.outcome = 'failed'
    assert '[bbbbbbbb]' in '\n'.join(ui.rows('*'))
    child.finished_at -= 31
    assert '[bbbbbbbb]' not in '\n'.join(ui.rows('*'))


def test_task_rows_are_this_conversations_tree_with_streaming_text() -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    parent, child = task(), task(task_id='b' * 32, parent_id='a' * 32)
    elsewhere = task(task_id='c' * 32, conversation_id='other')
    done = task(task_id='d' * 32)
    done.status, done.outcome, done.finished_at = 'finished', 'ok', time.time()
    ui.owner.records = {record.id: record for record in (done, child, elsewhere, parent)}
    ui.partial[child.id] = 'reading the registry'
    ui.progress[child.id] = Status(activity='running grep', model='test')

    rows = task_rows(ui)
    assert [(row.depth, row.task.id[0], row.info.status) for row in rows] == [
        (0, 'a', 'running'),
        (1, 'b', 'running'),
        (0, 'd', 'finished'),
    ]
    assert rows[1].info.activity == 'running grep'
    assert transcript_blocks(rows[1].task)[-1] == 'reading the registry'
    assert not child.messages, 'a row is a snapshot: the streaming text never reaches the record'


@pytest.mark.parametrize('name', ['Explore', 'Plan', 'general-purpose'])
async def test_stock_managed_specialists_and_general_purpose(tmp_path: Path, name: str) -> None:
    prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[0]
        assert isinstance(request, ModelRequest)
        prompt = sent_texts([request])[0]
        if len(messages) == 1:
            prompts.append(prompt)
            names = {tool.name for tool in info.function_tools}
            if prompt == 'parent':
                assert 'delegate_task' in names
                return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': name, 'task': 'child'})])
            if name in ('Explore', 'Plan'):
                assert names == {'read_file', 'list_directory', 'search_files', 'find_files', 'file_info'}
                assert not {'shell', 'run_code', 'write_file', 'edit_file', 'delegate_task'} & names
            else:
                assert {'shell', 'write_file', 'delegate_task'} <= names
        return ModelResponse(parts=[TextPart('evidence')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        for index, part in enumerate(respond(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    session = Session(
        create_stock_agent(FunctionModel(function=respond, stream_function=stream)),
        deps=None,
        workspace=tmp_path,
        plugins=[Coder(repo_context=False)],
    )
    session.delegations = ui.owner
    async with ui.owner.opened():
        result = await session.prompt('parent')
        assert result.output == 'evidence'
        (record,) = ui.owner.records.values()
        assert record.outcome == 'ok', record.output
        assert record.resumable == (name == 'general-purpose')
        assert prompts == ['parent', 'child']


async def test_partial_stream_and_lifecycle_routing() -> None:
    output = io.StringIO()
    console = Console(file=output)
    ui = Tasks(console=console, conversation_id=lambda: 'root', directory=None)
    record = task()
    ui.owner.records[record.id] = record
    assert ui.snapshots()[0].messages == []
    start = PartStartEvent(index=0, part=TextPart('first'))
    await ui.observe(DelegationTaskEvent(task=record, event=start))
    await ui.observe(DelegationTaskEvent(task=record, event=PartDeltaEvent(index=0, delta=TextPartDelta(' second'))))
    assert 'first second' in str(ui.snapshots()[0].messages)
    assert record.messages == []
    await ui.observe(DelegationTaskEvent(task=record, event=PartEndEvent(index=0, part=TextPart('first second'))))
    assert ui.snapshots()[0].messages == []
    assert task_row(start) is None
    event = DelegationStartedEvent(agent_name='self', task='hello', truncated=False, model=None)
    event.task_id = record.id
    await ui.observe(DelegationTaskEvent(task=record, event=event))
    assert 'general-purpose' not in output.getvalue()
    await ui.observe(DelegationTaskEvent(task=record, event=start, model_name='child-model'))
    assert 'general-purpose [aaaaaaaa] · child-model hello' in output.getvalue()
    assert output.getvalue().count('general-purpose') == 1
    received: list[object] = []

    async def sink(event: object) -> None:
        received.append(event)

    ui.sink = sink
    await ui.observe(DelegationTaskEvent(task=record, event=event))
    assert received == []
    await ui.observe(DelegationTaskEvent(task=record, event=start, model_name='other-model'))
    assert received == [event]
    record.conversation_id = 'other'
    await ui.observe(DelegationTaskEvent(task=record, event=event))
    assert received == [event]
    record.conversation_id = 'root'
    record.status = 'finished'
    await ui.observe(DelegationTaskEvent(task=record))
    assert ui.rows('*') == ()
    assert 'No foreground' in ui.promote()
    assert ui.resolve('aaaa') is record
    with pytest.raises(ValueError, match='ambiguous'):
        ui.resolve('z')
    record.status = 'running'
    record.backgroundable = False
    assert 'workspace' in ui.promote()


@pytest.mark.parametrize('show_model', [True, False])
async def test_task_start_row_waits_for_model_unless_hidden(show_model: bool) -> None:
    output = io.StringIO()
    ui = Tasks(
        console=Console(file=output),
        conversation_id=lambda: 'root',
        directory=None,
        show_task_models=lambda: show_model,
    )
    record = task()
    event = DelegationStartedEvent(agent_name='worker', task='inspect', truncated=False, model=None)
    event.task_id = record.id
    await ui.observe(DelegationTaskEvent(task=record, event=event))
    assert ('worker [aaaaaaaa] inspect' in output.getvalue()) is not show_model
    await ui.observe(
        DelegationTaskEvent(task=record, event=PartStartEvent(index=0, part=TextPart('ok')), model_name='actual-model')
    )
    assert output.getvalue().count('worker [aaaaaaaa]') == 1
    assert ('· actual-model' in output.getvalue()) is show_model
    await ui.observe(
        DelegationTaskEvent(task=record, event=PartEndEvent(index=0, part=TextPart('ok')), model_name='actual-model')
    )
    assert output.getvalue().count('worker [aaaaaaaa]') == 1


@pytest.mark.parametrize('first', ['end', 'question'])
async def test_task_ending_or_asking_before_its_model_gets_its_start_row_without_one(
    first: Literal['end', 'question'],
) -> None:
    output = io.StringIO()
    ui = Tasks(console=Console(file=output), conversation_id=lambda: 'root', directory=None)
    record = task()
    event = DelegationStartedEvent(agent_name='worker', task='inspect', truncated=False, model=None)
    event.task_id = record.id
    await ui.observe(DelegationTaskEvent(task=record, event=event))
    released: AgentStreamEvent = (
        DelegationFinishedEvent(
            agent_name='worker',
            outcome='failed',
            output='failed',
            truncated=False,
            usage=None,
            duration_ms=1000,
            task_id=record.id,
        )
        if first == 'end'
        else TaskQuestionAskedEvent(task_id=record.id, agent_name='worker', question_id='q', question='Which?')
    )
    await ui.observe(DelegationTaskEvent(task=record, event=released))
    lines = output.getvalue().splitlines()
    assert lines[0] == '● worker [aaaaaaaa] inspect'
    assert lines[1] == ('  └ failed · 1s · /tasks to inspect' if first == 'end' else '? worker [aaaaaaaa] asks: Which?')
    await ui.observe(DelegationTaskEvent(task=record, model_name='too-late'))
    assert output.getvalue().splitlines() == lines


async def test_resumed_task_ending_before_its_model_does_not_show_the_earlier_model() -> None:
    output = io.StringIO()
    ui = Tasks(console=Console(file=output), conversation_id=lambda: 'root', directory=None)
    record = task()

    def start() -> DelegationTaskEvent:
        event = DelegationStartedEvent(agent_name='worker', task='inspect', truncated=False, model=None)
        event.task_id = record.id
        return DelegationTaskEvent(task=record, event=event)

    end = DelegationFinishedEvent(
        agent_name='worker',
        outcome='failed',
        output='failed',
        truncated=False,
        usage=None,
        duration_ms=1000,
        task_id=record.id,
    )
    await ui.observe(start())
    await ui.observe(
        DelegationTaskEvent(task=record, event=PartStartEvent(index=0, part=TextPart('ok')), model_name='old-model')
    )
    await ui.observe(DelegationTaskEvent(task=record, event=end))
    await ui.observe(start())
    await ui.observe(DelegationTaskEvent(task=record, event=end))
    starts = [line for line in output.getvalue().splitlines() if line.startswith('●')]
    assert starts == ['● worker [aaaaaaaa] · old-model inspect', '● worker [aaaaaaaa] inspect']


async def test_presentation_classifies_capability_owned_tool() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('renamed_delegate', {'agent_name': 'worker', 'task': 'go'})])
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('list_tasks', {})])
        return ModelResponse(parts=[TextPart('done')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        for part in respond(messages, info).parts:
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    events: list[AgentStreamEvent] = []

    async def receive(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    child = Agent(TestModel(custom_output_text='child'), deps_type=object, name='worker')
    parent = Agent(
        FunctionModel(function=respond, stream_function=stream),
        deps_type=object,
        capabilities=[
            SubAgents(
                agents=[SubAgent(child)], tool_name='renamed_delegate', agent_folders=None, task_control=TaskControl()
            ),
            TaskPresentation(),
        ],
    )
    await parent.run('go', event_stream_handler=receive)
    calls = [event for event in events if isinstance(event, FunctionToolCallEvent)]
    # The delegate tool shows as the task's rows, and a task-control tool of the same capability as a tool.
    assert [(event.part.tool_name, isinstance(event, DelegationToolCallEvent)) for event in calls] == [
        ('renamed_delegate', True),
        ('list_tasks', False),
    ]


def drive(*keys: str, screens: list[str]) -> Callable[[LiveApp], None]:
    """A scripted `run` for `open_tasks`: press `keys` on the view's thread and keep the screen after each."""

    def run(app: LiveApp) -> None:
        app.running = True
        screens.extend(press(app, key) for key in keys)

    return run


async def test_open_tasks_steers_and_controls_on_application_loop() -> None:
    screens: list[str] = []
    run = drive(*'go', 'enter', 'ctrl-b', 'ctrl-x', 'escape', screens=screens)
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)

    started = asyncio.Event()

    async def child(record: DelegationTask) -> str:
        started.set()
        await asyncio.Event().wait()
        return 'unreachable'  # pragma: no cover

    async with ui.owner.opened():
        foreground = asyncio.create_task(
            ui.owner.delegate(
                agent_name='worker',
                prompt='',
                conversation_id='root',
                model=None,
                background=False,
                resume=None,
                run=child,
            )
        )
        await started.wait()
        (record,) = ui.owner.records.values()
        assert await open_tasks(ui, run=run) == ''
        label = record.id[:8]
        assert '› go▌' in screens[1]
        assert f'Steered {label}.' in screens[2] and '› go▌' not in screens[2]
        assert f'Backgrounded {label}.' in screens[3] and f'Stopped {label}.' in screens[4]
        assert record.background and record.user_stopped
        assert label in await foreground, 'backgrounding released the delegate call that was waiting'


async def test_open_tasks_does_not_background_a_prompted_task() -> None:
    """Backgrounded, a prompted task would report to the conversation, which never asked for it."""
    screens: list[str] = []
    gate = asyncio.Event()

    async def work(record: DelegationTask) -> str:
        await gate.wait()
        return 'again'

    async def prompt_task(record: DelegationTask, text: str) -> str:
        return await ui.owner.delegate(
            agent_name=record.agent_name,
            prompt=text,
            conversation_id='root',
            model=None,
            background=False,
            resume=record.id,
            run=work,
        )

    ui = Tasks(
        console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None, prompt_task=prompt_task
    )
    record = task()
    record.status, record.outcome = 'finished', 'ok'
    ui.owner.records[record.id] = record
    async with ui.router.opened(view=ui):
        await ui.prompt(record.id, 'and the docs?')
        assert await open_tasks(ui, run=drive('ctrl-b', screens=screens)) == ''
        assert (record.status, record.background) == ('running', False)
        assert 'Steer · Nothing waits for a task you' in screens[0]
        gate.set()


async def test_promote_all_foreground_siblings() -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    started = asyncio.Event()

    async def child(record: DelegationTask) -> str:
        started.set()
        await asyncio.Event().wait()
        return 'unreachable'  # pragma: no cover

    async with ui.owner.opened():
        pending = asyncio.create_task(
            ui.owner.delegate(
                agent_name='worker',
                prompt='',
                conversation_id='root',
                model=None,
                background=False,
                resume=None,
                run=child,
            )
        )
        await started.wait()
        assert '1 task(s) moved' in ui.promote()
        assert 'not a result' in await pending


async def test_a_question_shows_once() -> None:
    """Shown as the asking task's own event, not as the copy in the stream of the run that delegated it."""
    output = io.StringIO()
    ui = Tasks(console=Console(file=output, width=200), conversation_id=lambda: 'root', directory=None)
    record = task()
    ui.owner.records[record.id] = record
    question = TaskQuestionAskedEvent(task_id=record.id, agent_name='self', question_id='q', question='Which?')
    received: list[object] = []

    async def sink(event: object) -> None:
        received.append(event)

    ui.sink = sink
    await ui.observe(DelegationTaskEvent(task=record, event=question))
    assert received == [question]
    child = task(task_id='b' * 32, parent_id=record.id)
    ui.owner.records[child.id] = child
    nested = TaskQuestionAskedEvent(task_id=child.id, agent_name='self', question_id='q', question='Which?')
    await ui.observe(DelegationTaskEvent(task=record, event=nested))
    assert received == [question], 'not the copy in its parent task stream'
    await ui.observe(DelegationTaskEvent(task=child, event=nested))
    assert received == [question, nested]
    ui.sink = None
    await ui.observe(DelegationTaskEvent(task=record, event=question))
    assert 'asks: Which?' in output.getvalue()


def test_question_row() -> None:
    event = TaskQuestionAskedEvent(task_id='a' * 32, agent_name='self', question_id='q', question='Which\nflavour?')
    row = task_row(event)
    assert row is not None
    assert row.plain == '? general-purpose [aaaaaaaa] asks: Which flavour?'


@pytest.mark.parametrize('success', [True, False])
def test_terminal_row_outcomes(success: bool) -> None:
    event = DelegationFinishedEvent(
        agent_name='worker',
        outcome='ok' if success else 'failed',
        output='untrusted',
        truncated=False,
        usage=None,
        duration_ms=1000.0,
    )
    row = task_row(event)
    if success:
        assert row is None
    else:
        assert row is not None
        assert '/tasks to inspect' in row.plain and 'untrusted' not in row.plain


async def test_presentation_keeps_ordinary_tool_events() -> None:
    def ordinary() -> str:
        return 'tool result'

    agent = Agent(TestModel(), deps_type=object, tools=[ordinary], capabilities=[TaskPresentation()])
    events: list[AgentStreamEvent] = []

    async def receive(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    await agent.run('go', event_stream_handler=receive)
    assert any(isinstance(event, FunctionToolCallEvent) for event in events)
    assert not any(isinstance(event, DelegationToolCallEvent) for event in events)


async def test_task_commands_and_plugin_lifetime(tmp_path: Path) -> None:

    from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt

    shell = shell_for(tmp_path, ForkModel(), io.StringIO())
    assert shell.tasks.owner.directory == tmp_path / 'sessions.db.tasks'
    record = task()
    record.conversation_id = shell.session.summary.id
    shell.tasks.owner.records[record.id] = record
    assert shell.plugins_busy('/plugins list')
    assert not shell.plugins_busy('/tasks')
    with pytest.raises(ValueError, match='Usage'):
        await shell.tasks_command(['bad'])
    async with shell.tasks.owner.opened():
        assert 'Stopping' in await shell.tasks_command(['stop', 'aaaa'])
        assert record.user_stopped
        assert not shell.plugins_busy('/plugins list')
        assert 'may now be resumed' in await shell.tasks_command(['resume', 'aaaa'])
        assert not record.user_stopped
        assert 'moved to background' in await shell.tasks_command(['background', 'aaaa'])
        shell.editor = LivePrompt(
            history=InMemoryHistory(),
            console=shell.console,
            commands=shell.commands,
            images=shell.images,
            interrupts=shell.interrupts,
            toolbar=lambda: [],
        )
        assert 'Resume requested' in await shell.tasks_command(['resume', 'aaaa'])
        assert record.id in shell.editor.queued_messages[0]
    await shell.forks.close()


async def test_resume_names_the_configured_delegate_tool(tmp_path: Path) -> None:
    """`/tasks resume` names a renamed delegate tool; no model is called, so there is nothing to record."""
    child = Agent(TestModel(), name='worker')
    agent = Agent(
        FunctionModel(stream_function=ForkModel().respond),
        capabilities=[SubAgents(agents=[SubAgent(child)], tool_name='hand_off', agent_folders=None)],
    )
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), width=200),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    record = task()
    record.conversation_id, record.status = shell.session.summary.id, 'finished'
    shell.tasks.owner.records[record.id] = record
    entered: list[str] = []
    shell.tasks.send_input = entered.append
    async with shell.tasks.owner.opened():
        assert 'hand_off(resume=' in await shell.tasks_command(['resume', 'aaaa'])
        await shell.tasks.resume(record.id)
        shell.editor = LivePrompt(
            history=InMemoryHistory(),
            console=shell.console,
            commands=shell.commands,
            images=shell.images,
            interrupts=shell.interrupts,
            toolbar=lambda: [],
        )
        assert 'Resume requested' in await shell.tasks_command(['resume', 'aaaa'])
    assert entered and 'using hand_off with' in entered[0]
    assert 'using hand_off with' in shell.editor.queued_messages[0]
    await shell.forks.close()


async def test_tasks_without_arguments_opens_the_live_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    screens: list[str] = []
    monkeypatch.setattr(session_runtime, 'open_tasks', partial(open_tasks, run=drive('escape', screens=screens)))
    shell = shell_for(tmp_path, ForkModel(), io.StringIO())
    record = task(conversation_id=shell.session.summary.id)
    shell.tasks.owner.records[record.id] = record
    assert await shell.commands.execute_async('/tasks') == ''
    assert 'worker aaaaaaaa' in screens[0] and 'Type to steer worker, then Enter.' in screens[0]
    await shell.forks.close()


async def test_live_partial_tail_is_bounded_without_changing_history() -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    record = task()
    ui.owner.records[record.id] = record
    text = 'x' * 100000
    await ui.observe(DelegationTaskEvent(task=record, event=PartStartEvent(index=0, part=TextPart(text))))
    assert len(ui.partial[record.id]) == 65536
    assert 'Live preview tail' in str(ui.snapshots()[0].messages)
    assert not record.messages
    record.messages = [ModelResponse(parts=[TextPart(text)])]
    await ui.observe(DelegationTaskEvent(task=record, event=PartEndEvent(index=0, part=TextPart(text))))
    assert ui.snapshots()[0].messages == record.messages
    assert not ui.partial_truncated


async def test_snapshots_share_history_instead_of_copying_it() -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    record = task()
    record.messages = [ModelResponse(parts=[TextPart('settled')])]
    ui.owner.records[record.id] = record
    await ui.observe(DelegationTaskEvent(task=record, event=PartStartEvent(index=0, part=TextPart('live'))))
    (snapshot,) = ui.snapshots()
    assert snapshot.messages[0] is record.messages[0]
    assert isinstance(live := snapshot.messages[1], ModelResponse) and live.parts == [TextPart('live')]
    assert len(record.messages) == 1


async def test_main_user_interrupt_marks_foreground_child_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import signal

    from pydantic_ai_pax import chat
    from pydantic_ai_pax.config.settings_store import SettingsStore
    from tests.pax.test_app_edges import inputs

    inputs(monkeypatch, ['parent', '/exit'])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        request = messages[0]
        assert isinstance(request, ModelRequest)
        prompt = sent_texts([request])[0]
        if prompt == 'child':
            signal.raise_signal(signal.SIGINT)
            await asyncio.Event().wait()
        elif len(messages) == 1:
            yield {0: DeltaToolCall(name='delegate_task', json_args='{"agent_name":"self","task":"child"}')}
        else:
            yield 'parent'  # pragma: lax no cover

    await chat(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[Coder(repo_context=False)],
        builtin_plugins=(),
        store=SettingsStore(tmp_path / 'config.db'),
        console=Console(file=io.StringIO()),
    )
    files = list((tmp_path / 'sessions.db.tasks').glob('*.json'))
    assert len(files) == 1
    record = json.loads(files[0].read_text())
    assert record['user_stopped'] is True
    assert record['outcome'] == 'cancelled'


async def test_managed_code_mode_delegation_has_one_typed_row(tmp_path: Path) -> None:
    pytest.importorskip('pydantic_monty')
    from pydantic_ai_pax.runtime.sandbox_calls import DelegationCallStartedEvent, SandboxCallOrder
    from pydantic_ai_pax.runtime.speculation import SpeculationCounters
    from pydantic_ai_pax.runtime.speculative_mode import speculative_capabilities
    from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer
    from tests.pax.test_speculative_mode import streamed

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[0]
        assert isinstance(request, ModelRequest)
        prompt = sent_texts([request])[0]
        if prompt == 'parent' and len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart('run_code', {'code': 'await delegate_task(agent_name="self", task="child")'})]
            )
        return ModelResponse(parts=[TextPart('evidence')])

    output = io.StringIO()
    console = Console(file=output)
    ui = Tasks(console=console, conversation_id=lambda: 'root', directory=None)
    renderer = StreamRenderer(console, stop_loading=lambda: None, renderers=[ui.row])
    ui.sink = renderer.on_stream_event
    seen: list[AgentStreamEvent] = []

    async def receive(event: AgentStreamEvent) -> None:
        seen.append(event)
        await renderer.on_stream_event(event)

    coder = Coder[None](repo_context=False)
    session = Session(
        create_stock_agent(streamed(respond)),
        deps=None,
        workspace=tmp_path,
        plugins=[coder, *speculative_capabilities(SpeculationCounters(), (coder,))],
        on_stream_event=receive,
    )
    ui.conversation_id = lambda: session.summary.id
    session.delegations = ui.owner
    async with ui.owner.opened():
        assert (await session.prompt('parent')).output == 'evidence'
    await renderer.finish()
    starts = [event for event in seen if isinstance(event, DelegationCallStartedEvent)]
    assert len(starts) == 1
    assert SandboxCallOrder().tool_events(starts[0]) == []
    assert '● delegate_task' not in output.getvalue()
    assert output.getvalue().count('general-purpose [') == 1


@pytest.mark.parametrize('timing', ['idle', 'active', 'restored'])
async def test_background_completion_continues_parent_without_user_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timing: str
) -> None:
    import anyio
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from pydantic_ai_harness.sub_agents import DelegationTaskEvent
    from pydantic_ai_pax.config.project_settings import ProjectSettings
    from pydantic_ai_pax.config.settings_store import SettingsStore
    from pydantic_ai_pax.runtime.session_runtime import create_shell
    from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt

    child_started, release, idle, continued, finished = (asyncio.Event() for _ in range(5))
    captured: list[list[ModelMessage]] = []
    output = io.StringIO()
    reads = 0
    original_read = LivePrompt.read

    async def read(live: LivePrompt) -> str:
        nonlocal reads
        reads += 1
        if reads == 2:
            idle.set()
        return await original_read(live)

    monkeypatch.setattr(LivePrompt, 'read', read)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        request = messages[0]
        assert isinstance(request, ModelRequest)
        first = sent_texts([request])[0]
        if first == 'child':
            child_started.set()
            await release.wait()
            yield 'Admiral Fluff commands the cheese fleet.'
        elif any(task_texts(message) for message in messages if isinstance(message, ModelRequest)):
            captured.append(messages)
            yield 'Pirate hamster reporting for duty.'
            continued.set()
        elif len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name='delegate_task', json_args='{"agent_name":"self","task":"child","background":true}'
                )
            }
        else:
            if timing == 'active':
                await release.wait()
            yield 'Background work launched.'

    shell = create_shell(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[Coder(repo_context=False)],
        usage_limits=None,
        console=Console(file=output, force_terminal=True, width=100, height=24),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )

    original_observer = shell.tasks.owner.observer

    async def observe(progress: DelegationTaskEvent) -> None:
        assert original_observer is not None
        await original_observer(progress)
        if progress.task.status == 'finished':
            finished.set()

    shell.tasks.owner.observer = observe
    if timing == 'restored':
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
            async with anyio.create_task_group() as group:
                group.start_soon(shell.run)
                pipe.send_text('launch\r')
                await idle.wait()
                # Nothing wakes this process, so the report waits for the restart. With no editor wake,
                # `Tasks.deliver` falls back to the session wake, so that is cut too. `can_wake` is a class property,
                # so patching it would also stop the restored shell below.
                shell.tasks.wake = None
                monkeypatch.setattr(shell.tasks, '_wake_session', None)
                release.set()
                await finished.wait()
                assert shell.editor is not None
                shell.editor.submit('/exit')
        assert not captured
        shell = create_shell(
            create_stock_agent(FunctionModel(stream_function=stream)),
            deps=None,
            plugins=[Coder(repo_context=False)],
            usage_limits=None,
            console=Console(file=output, force_terminal=True, width=100, height=24),
            settings=None,
            store=SettingsStore(tmp_path / 'config.db'),
            builtin_plugins=(),
            project=ProjectSettings(),
            headless=True,
            summary=shell.session.summary,
            message_history=shell.session.messages,
        )
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(shell.run)
            if timing != 'restored':
                pipe.send_text('launch\r')
                await child_started.wait()
                if timing == 'idle':
                    await idle.wait()
                assert shell.editor is not None
                shell.editor.buffer.replace('keep this unfinished draft')
                release.set()
            await continued.wait()
            assert shell.editor is not None
            assert shell.editor.buffer.text == ('' if timing == 'restored' else 'keep this unfinished draft')
            shell.editor.submit('/exit')
    assert len(captured) == 1
    prompts = [
        part.content
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and not is_task_report(part)
    ]
    assert prompts == ['launch']
    # The report rides the user channel, but a restored transcript doesn't show it as something the user typed.
    assert len(turn_starts(shell.session.messages)) == 1
    assert [item.text for item in history_items(shell.session.messages) if item.kind == 'user'] == ['launch']
    (record,) = shell.tasks.owner.records.values()
    assert record.delivered
    last = shell.session.messages[-1]
    assert isinstance(last, ModelResponse)
    assert any(
        isinstance(part, TextPart) and part.content == 'Pirate hamster reporting for duty.' for part in last.parts
    )
    assert shell.tasks.wake is None


async def test_cancelling_a_turn_leaves_its_background_child_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user's stop ends the turn; a child that turn started in the background runs on and still reports."""
    child_started, parent_waiting, idle, release, continued = (asyncio.Event() for _ in range(5))
    reads = 0
    original_read = LivePrompt.read

    async def read(live: LivePrompt) -> str:
        nonlocal reads
        reads += 1
        if reads == 2:
            idle.set()
        return await original_read(live)

    monkeypatch.setattr(LivePrompt, 'read', read)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        request = messages[0]
        assert isinstance(request, ModelRequest)
        first = sent_texts([request])[0]
        if first == 'child':
            child_started.set()
            await release.wait()
            yield 'Child finished.'
        elif any(task_texts(message) for message in messages if isinstance(message, ModelRequest)):
            yield 'Report read.'
            continued.set()
        elif len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name='delegate_task', json_args='{"agent_name":"self","task":"child","background":true}'
                )
            }
        else:
            parent_waiting.set()
            await asyncio.Event().wait()

    shell = create_shell(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[Coder(repo_context=False)],
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=100, height=24),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(shell.run)
            pipe.send_text('launch\r')
            await child_started.wait()
            await parent_waiting.wait()
            assert shell.interrupts.cancel(exit_on_repeat=False)
            await idle.wait()
            (record,) = shell.tasks.owner.records.values()
            assert (record.status, record.outcome, record.user_stopped) == ('running', None, False)
            release.set()
            assert shell.editor is not None
            # After a user interrupt, the finished report waits until the user presses Enter or sends a prompt.
            while 'background task results' not in shell.editor.notice:
                await anyio.lowlevel.checkpoint()
            assert (record.status, record.outcome, record.output) == ('finished', 'ok', 'Child finished.')
            assert not record.delivered and not continued.is_set()
            pipe.send_text('\r')
            await continued.wait()
            # Delivery is confirmed once the model's response to the request carrying the report is accepted.
            while not record.delivered:
                await anyio.lowlevel.checkpoint()
            assert not record.user_stopped
            shell.editor.submit('/exit')


async def test_consumed_background_report_does_not_start_another_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt, PromptWakeup

    shell = shell_for(tmp_path, ForkModel(), io.StringIO())
    shell.console = Console(file=io.StringIO(), force_terminal=True, width=100, height=24)
    Terminal[None, str](console=shell.console, transcript=TranscriptBuffer(), history=InMemoryHistory()).attach(shell)
    reads = 0

    async def read(live: LivePrompt) -> str:
        nonlocal reads
        reads += 1
        if reads == 1:
            raise PromptWakeup
        raise EOFError

    monkeypatch.setattr(LivePrompt, 'read', read)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        assert await shell.run() == 'eof'
    assert reads == 2
    assert shell.session.messages == []


def task_texts(request: ModelMessage) -> list[str]:
    """The task reports and questions a request carries, as the model sees them framed."""
    assert isinstance(request, ModelRequest)
    texts = [
        ''.join(item.content for item in part.content if isinstance(item, TextContent))
        for part in request.parts
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
    ]
    return [
        text
        for text in texts
        if text.startswith(('<pyai:data kind="subagents.task_output" ', '<pyai:data kind="subagents.task_question" '))
    ]


@pytest.mark.parametrize('timing', ['idle', 'active'])
async def test_a_background_task_question_reaches_the_parent_which_answers_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timing: Literal['idle', 'active']
) -> None:
    """The question shows once, whether it comes during a turn or wakes the idle parent, as a report does."""
    release, idle, continued, asked = (asyncio.Event() for _ in range(4))
    activities: list[str] = []
    output = io.StringIO()
    reads = 0
    original_read = LivePrompt.read

    async def read(live: LivePrompt) -> str:
        nonlocal reads
        reads += 1
        if reads == 2:
            idle.set()
        return await original_read(live)

    monkeypatch.setattr(LivePrompt, 'read', read)
    questions = 0

    def counted(
        event: AgentStreamEvent,
        *,
        model_name: str | None = None,
        show_model: bool = True,
        started_at: float | None = None,
    ) -> Text | None:
        nonlocal questions
        questions += isinstance(event, TaskQuestionAskedEvent)
        return task_row(event, model_name=model_name, show_model=show_model, started_at=started_at)

    # The task panel's rows and the main run's stream both render through `Tasks.row`, which calls it.
    monkeypatch.setattr('pydantic_ai_pax.runtime.tasks.task_row', counted)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        first, last = messages[0], messages[-1]
        assert isinstance(first, ModelRequest) and isinstance(last, ModelRequest)
        prompt = sent_texts([first])[0]
        if prompt == 'child':
            if len(messages) == 1:
                await release.wait()
                yield {0: DeltaToolCall(name='ask_parent', json_args='{"question":"Which flavour?"}')}
            else:
                answer = next(part.content for part in last.parts if isinstance(part, ToolReturnPart))
                yield f'Chose {answer}'
        elif any(text.startswith('<pyai:data kind="subagents.task_output" ') for text in task_texts(last)):
            yield 'Report read.'
            continued.set()
        elif question := next(
            (text for text in task_texts(last) if text.startswith('<pyai:data kind="subagents.task_question" ')), None
        ):
            match = re.search(r'task_id="([0-9a-f]{32})"', question)
            assert match is not None
            arguments = f'{{"task_id":"{match[1]}","answer":"cheddar"}}'
            yield {0: DeltaToolCall(name='answer_task', json_args=arguments)}
        elif len(messages) == 1:
            arguments = '{"agent_name":"self","task":"child","background":true}'
            yield {0: DeltaToolCall(name='delegate_task', json_args=arguments)}
        else:
            if timing == 'active' and len(messages) == 3:
                # The question comes while this turn runs, and is queued on it.
                release.set()
                await asked.wait()
            yield 'Waiting.'

    shell = create_shell(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[Coder(repo_context=False, task_control=TaskControl())],
        usage_limits=None,
        console=Console(file=output, force_terminal=True, width=100, height=24),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    original_observer = shell.tasks.owner.observer

    async def observe(update: DelegationTaskEvent) -> None:
        assert original_observer is not None
        await original_observer(update)
        activities.append(shell.tasks.info(update.task).activity)
        # The owner tells its observer once the question is pending.
        if isinstance(update.event, TaskQuestionAskedEvent):
            asked.set()

    shell.tasks.owner.observer = observe
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(shell.run)
            pipe.send_text('launch\r')
            await idle.wait()
            release.set()
            await continued.wait()
            assert shell.editor is not None
            shell.editor.submit('/exit')
    (record,) = shell.tasks.owner.records.values()
    assert (record.outcome, record.output) == ('ok', 'Chose cheddar')
    assert 'asks: Which flavour?' in output.getvalue()
    assert questions == 1
    # Once the question is pending, the task's row says it waits.
    assert 'waiting for an answer' in activities
    prompts = [
        part.content
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and not is_task_report(part)
    ]
    assert prompts == ['launch']
    # The question rides the user channel too, but a restored transcript doesn't show it as something the user typed.
    assert len(turn_starts(shell.session.messages)) == 1
    assert [item.text for item in history_items(shell.session.messages) if item.kind == 'user'] == ['launch']


async def test_a_custom_agent_with_task_control_shows_its_tasks_questions(tmp_path: Path) -> None:
    """Without the tasks' feed, the run's own stream shows the question."""

    async def child(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='ask_parent', json_args='{"question":"Which flavour?"}')}
        else:
            yield 'Chose it.'

    async def parent(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        returns = [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        if not returns:
            yield {0: DeltaToolCall(name='delegate_task', json_args='{"agent_name":"helper","task":"Pick."}')}
        elif len(returns) == 1:
            match = re.search(r'([0-9a-f]{32})', str(returns[0]))
            assert match is not None
            yield {0: DeltaToolCall(name='answer_task', json_args=f'{{"task_id":"{match[1]}","answer":"cheddar"}}')}
        else:
            yield 'Done.'

    helper = Agent(FunctionModel(stream_function=child), name='helper')
    agent = Agent(
        FunctionModel(stream_function=parent),
        capabilities=[SubAgents(agents=[SubAgent(helper, description='Helps.')], task_control=TaskControl())],
    )
    output = io.StringIO()
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=200),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    with anyio.fail_after(10):
        ended = await shell.run_turn(TurnStart(text='Go.'))
    assert ended.outcome == 'completed', ended.error
    assert output.getvalue().count('asks: Which flavour?') == 1


async def test_a_question_asked_after_a_turns_last_read_starts_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question asked once the turn read its last queued message, as it still receives, waits for the next turn."""
    ending, queued, idle, continued = (asyncio.Event() for _ in range(4))
    reads = 0
    original_read = LivePrompt.read

    async def read(live: LivePrompt) -> str:
        nonlocal reads
        reads += 1
        if reads == 2:
            idle.set()
        return await original_read(live)

    monkeypatch.setattr(LivePrompt, 'read', read)

    @dataclass
    class AskAfterTheLastRead(AbstractCapability[None]):
        """Holds the first turn's end, past its last read of queued messages, until the child asked."""

        held: bool = False

        async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            if not self.held:
                self.held = True
                ending.set()
                await queued.wait()
            return result

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        first, last = messages[0], messages[-1]
        assert isinstance(first, ModelRequest) and isinstance(last, ModelRequest)
        prompt = sent_texts([first])[0]
        if prompt == 'child':
            if len(messages) == 1:
                await ending.wait()
                yield {0: DeltaToolCall(name='ask_parent', json_args='{"question":"Which flavour?"}')}
            else:
                yield f'Chose {next(part.content for part in last.parts if isinstance(part, ToolReturnPart))}'
        elif question := next(
            (text for text in task_texts(last) if text.startswith('<pyai:data kind="subagents.task_question" ')), None
        ):
            match = re.search(r'task_id="([0-9a-f]{32})"', question)
            assert match is not None
            yield {0: DeltaToolCall(name='answer_task', json_args=f'{{"task_id":"{match[1]}","answer":"cheddar"}}')}
        elif any(text.startswith('<pyai:data kind="subagents.task_output" ') for text in task_texts(last)):
            yield 'Report read.'
            continued.set()
        elif len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name='delegate_task', json_args='{"agent_name":"self","task":"child","background":true}'
                )
            }
        else:
            yield 'Started.'

    shell = create_shell(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[Coder(repo_context=False, task_control=TaskControl()), AskAfterTheLastRead()],
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=100, height=24),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    original_observer = shell.tasks.owner.observer

    async def observe(update: DelegationTaskEvent) -> None:
        assert original_observer is not None
        await original_observer(update)
        if isinstance(update.event, TaskQuestionAskedEvent):
            queued.set()

    shell.tasks.owner.observer = observe
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(shell.run)
            pipe.send_text('launch\r')
            await idle.wait()
            # Nothing was typed: the question woke the prompt for the turn that answered it, and the report the next.
            await continued.wait()
            assert shell.editor is not None
            shell.editor.submit('/exit')
    (record,) = shell.tasks.owner.records.values()
    assert (record.outcome, record.output) == ('ok', 'Chose cheddar')


async def saved_task(directory: Path) -> str:
    """A settled task saved in `directory` by an earlier process: two requests, one tool call."""
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=directory)
    record = task()
    record.status, record.outcome = 'finished', 'ok'
    record.messages = [
        ModelRequest(parts=[UserPromptPart('go')]),
        ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id='a')], usage=RequestUsage(input_tokens=10)),
        ModelRequest(parts=[ToolReturnPart('look', 'ok', tool_call_id='a')]),
        ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=20, output_tokens=3)),
    ]
    async with ui.owner.opened():
        ui.owner.records[record.id] = record
        await ui.owner.save(record)
    return record.id


SAVED_USAGE = RunUsage(input_tokens=30, output_tokens=3, requests=2, tool_calls=1)


async def test_a_settled_tasks_usage_comes_from_its_record_not_its_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id = await saved_task(tmp_path)
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=tmp_path)
    async with ui.owner.opened():
        assert ui.owner.records[task_id].messages == []
        monkeypatch.setattr(ui.owner, 'history', Mock(side_effect=AssertionError('the history was read')))
        assert ui.info(ui.owner.records[task_id]).usage == SAVED_USAGE
        assert [info.usage for info in ui.listing()] == [SAVED_USAGE]

        # A finished task not in `owner.records` returns empty usage inline instead of scheduling a read.
        detached = task(task_id='b' * 32)
        detached.status, detached.outcome = 'finished', 'ok'
        assert ui.info(detached).usage == RunUsage()
        assert not ui._usage_reads  # pyright: ignore[reportPrivateUsage]

        # A finished task still holding its history in memory counts it inline without reading the file.
        in_memory = task(task_id='c' * 32)
        in_memory.status, in_memory.outcome = 'finished', 'ok'
        in_memory.messages = [ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=5))]
        ui.owner.records[in_memory.id] = in_memory
        assert ui.info(in_memory).usage == RunUsage(input_tokens=5, requests=1)
        assert not ui._usage_reads  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('mode', ['ok', 'oserror', 'corrupt'])
async def test_a_task_saved_without_usage_has_its_history_parsed_once_off_the_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: Literal['ok', 'oserror', 'corrupt'],
) -> None:
    task_id = await saved_task(tmp_path)
    path = tmp_path / f'{task_id}.json'
    data = json.loads(path.read_text())
    del data['usage']
    path.write_text(json.dumps(data))

    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=tmp_path)
    async with ui.owner.opened():
        if mode == 'corrupt':
            path.write_text(json.dumps(data | {'messages': [{'secret_key': 'top-secret-value'}]}))
        record = ui.owner.records[task_id]
        threads: list[threading.Thread] = []
        read = ui.owner.history

        def counted(task_id: str) -> list[ModelMessage]:
            threads.append(threading.current_thread())
            if mode == 'oserror':
                raise OSError('unreadable')
            return read(task_id)

        monkeypatch.setattr(ui.owner, 'history', counted)
        assert ui.info(record).usage == RunUsage()
        assert ui.info(record).usage == RunUsage()
        with caplog.at_level(logging.WARNING, logger='pydantic_ai_pax.runtime.tasks'):
            await asyncio.gather(*ui._usage_reads.values())  # pyright: ignore[reportPrivateUsage]
        assert not ui._usage_reads  # pyright: ignore[reportPrivateUsage]
        expected = SAVED_USAGE if mode == 'ok' else RunUsage()
        assert ui.info(record).usage == expected
        assert ui.listing()[0].usage == expected
        assert len(threads) == 1
        assert threads[0] is not threading.main_thread()
        if mode == 'corrupt':
            assert 'top-secret-value' not in caplog.text
            assert 'secret_key' not in caplog.text
            assert 'messages:' in caplog.text


async def test_stopping_a_sessions_prompts_cancels_its_usage_reads(tmp_path: Path) -> None:
    """Not a VCR test: it checks that local usage-read tasks are cancelled on close, which a cassette cannot show."""
    task_id = await saved_task(tmp_path)
    path = tmp_path / f'{task_id}.json'
    data = json.loads(path.read_text())
    del data['usage']
    path.write_text(json.dumps(data))
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=tmp_path)
    async with ui.owner.opened():
        ui.info(ui.owner.records[task_id])
        (read,) = ui._usage_reads.values()  # pyright: ignore[reportPrivateUsage]
        await ui.stop_prompts()
        assert read.cancelled()
        assert not ui._usage_reads  # pyright: ignore[reportPrivateUsage]


async def test_a_session_leaving_cancels_every_task_of_its_own_before_the_last_closes_the_owner(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One task failing to drain leaves the others cancelled, and the last session waits for the cancelling (#17925).

    Not a VCR test: it checks the lock and cancellation order of local task teardown, with no model request.
    """
    router = TaskRouter(directory=None)
    first, last = (
        Tasks(console=Console(file=io.StringIO()), conversation_id=lambda name=name: name, router=router)
        for name in ('first', 'last')
    )
    stuck, other = task(conversation_id='first'), task(task_id='b' * 32, conversation_id='first')
    router.owner.records = {stuck.id: stuck, other.id: other}
    cancelled: list[str] = []
    left: list[str] = []
    release = anyio.Event()

    async def cancel(task_id: str, *, user: bool = True) -> None:
        cancelled.append(task_id)
        await release.wait()
        if task_id == stuck.id:
            raise RuntimeError('did not finish')

    monkeypatch.setattr(router.owner, 'cancel', cancel)
    sessions = {view.conversation_id(): router.opened(view=view) for view in (first, last)}
    for session in sessions.values():
        await session.__aenter__()

    async def leave(name: str) -> None:
        await sessions[name].__aexit__(None, None, None)
        left.append(name)

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(leave, 'first')
            await anyio.wait_all_tasks_blocked()
            group.start_soon(leave, 'last')
            await anyio.wait_all_tasks_blocked()
            try:
                assert left == []
            finally:
                release.set()
    assert cancelled == [stuck.id, other.id]
    assert left == ['first', 'last']
    assert f'Delegated task {stuck.id} did not cancel cleanly' in caplog.text


async def test_promote_single_tool_and_delegate_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    async with live_tools(('c1', 'run_command'), ('d1', 'delegate_task')) as (calls, _):
        ui, picker_calls = tasks_with(calls, request_picker=True)

        # `delegate_task` is ignored by `_foreground_tools`, so only `run_command` counts -> direct background, no picker.
        assert ui.promote() == 'Moved `run_command` to background.'
        assert [c.call_id for c in calls.live() if c.backgrounded] == ['c1']
        assert picker_calls == []

        # Pressing Ctrl+B again once already backgrounded finds nothing left in foreground.
        assert ui.promote() == 'No foreground tasks. /tasks opens the task inspector.'

    # A single foreground tool that raced with completion reports that tool already finished (with control bytes escaped).
    def _reject_background(_call: object) -> bool:
        return False

    async with live_tools(('c2', 'run_\x1b[31mcommand')) as (raced_calls, _):
        monkeypatch.setattr(raced_calls, 'background', _reject_background)
        ui_raced, _ = tasks_with(raced_calls)
        assert ui_raced.promote() == r'`run_\x1b[31mcommand` already finished.'

    # Non-backgroundable foreground task + single foreground tool -> backgrounds that single tool directly.
    async with live_tools(('c3', 'run_command')) as (calls3, _):
        ui3, picker_calls3 = tasks_with(calls3, request_picker=True)
        record = task()
        record.backgroundable = False
        ui3.owner.records[record.id] = record
        assert ui3.promote() == 'Moved `run_command` to background.'
        assert picker_calls3 == []


async def test_promote_multiple_items_requests_picker_or_backgrounds_all() -> None:
    # Two foreground tools with `request_picker` -> opens picker (returns empty notice synchronously).
    async with live_tools(('c1', 'run_command'), ('c2', 'run_code')) as (calls, _):
        ui, picker_calls = tasks_with(calls, request_picker=True)
        assert ui.promote() == ''
        assert picker_calls == [True]
        assert all(not c.backgrounded for c in calls.live())

        # Without `request_picker`, falls back to backgrounding all eligible tools.
        ui_no_picker, _ = tasks_with(calls, request_picker=None)
        assert ui_no_picker.promote() == 'Moved `run_command`, `run_code` to background.'
        assert {c.call_id for c in calls.live() if c.backgrounded} == {'c1', 'c2'}

    # Mixed foreground task + foreground tool without picker backgrounds both.
    async with live_tools(('c1', 'run_command')) as (mixed_calls, _):
        ui_mixed, _ = tasks_with(mixed_calls, request_picker=False)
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


async def test_wake_if_waiting_wakes_for_exit_cancelled_reports_and_pending_questions(tmp_path: Path) -> None:
    """Restart settles orphaned background tasks, and `wake_if_waiting` wakes for both pending reports and questions."""
    owner_dir = tmp_path / 'tasks'
    owner_dir.mkdir(parents=True)
    dead_record = DelegationTask(
        id='dead1234' + '0' * 24,
        agent_name='self',
        prompt='background work',
        conversation_id='conv-restart',
        status='running',
        background=True,
        owner_pid=999_999_999,
    )
    (owner_dir / f'{dead_record.id}.json').write_bytes(TypeAdapter(DelegationTask).dump_json(dead_record))

    editor_wokes = 0
    session_wokes = 0

    def wake_editor() -> None:
        nonlocal editor_wokes
        editor_wokes += 1

    def wake_session() -> None:
        nonlocal session_wokes
        session_wokes += 1

    active_id = 'other-conv'
    tasks = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: active_id,
        directory=owner_dir,
        can_wake=lambda: True,
        wake_session=wake_session,
    )
    async with tasks.router.opened(view=tasks):
        settled = tasks.owner.records[dead_record.id]
        assert settled.status == 'finished' and settled.outcome == 'cancelled'
        assert 'Execution interrupted by process exit' in settled.output
        assert editor_wokes == 0 and session_wokes == 0

        # Switching to the resumed conversation without an editor wakes via `wake_session` (served/web mode).
        active_id = 'conv-restart'
        tasks.wake_if_waiting()
        assert session_wokes == 1 and editor_wokes == 0

        # With an attached terminal editor, `wake_if_waiting` wakes the editor directly.
        tasks.wake = wake_editor
        tasks.wake_if_waiting()
        assert editor_wokes == 1

        # A pending unqueued task question in another conversation also triggers `wake_if_waiting` when switched to.
        asking = task(task_id='a5123456' + '0' * 24, conversation_id='conv-question')
        tasks.owner.records[asking.id] = asking
        question_task = asyncio.create_task(tasks.owner.ask(task_id=asking.id, question_id='q1', question='Which env?'))
        await anyio.lowlevel.checkpoint()
        assert tasks.owner.questions(conversation_id='conv-question') == [asking]
        tasks.wake = None
        active_id = 'conv-question'
        tasks.wake_if_waiting()
        assert session_wokes == 2 and editor_wokes == 1
        tasks.wake = wake_editor
        tasks.wake_if_waiting()
        assert editor_wokes == 2
        tasks.owner.answer(asking.id, question_id='q1', answer='staging')
        assert await question_task == 'staging'


async def test_resume_switch_and_loop_startup_wake_for_pending_delegation_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both `/resume` (`on_conversation_switch`) and `SessionRuntime.loop()` wake served sessions for pending reports."""
    woke_on_loop = asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'Noted the report.'

    shell = create_shell(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[Coder(repo_context=False)],
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=100, height=24),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    conv_id = shell.session.summary.id
    owner_dir = shell.process.tasks.owner.directory
    assert owner_dir is not None
    owner_dir.mkdir(parents=True, exist_ok=True)
    dead_record = DelegationTask(
        id='10091234' + '0' * 24,
        agent_name='self',
        prompt='interrupted task',
        conversation_id=conv_id,
        status='running',
        background=True,
        owner_pid=999_999_999,
    )
    (owner_dir / f'{dead_record.id}.json').write_bytes(TypeAdapter(DelegationTask).dump_json(dead_record))

    # 1. `on_conversation_switch` (`/resume` hook) wakes even with no attached editor when `can_wake` allows it.
    switch_wokes = 0
    monkeypatch.setattr(shell.tasks, '_can_wake', lambda: True)
    monkeypatch.setattr(shell.tasks, '_wake_session', lambda: woke_on_loop.set())

    async def fake_read_loop() -> Literal['exit']:
        assert shell.tasks.wake is None
        assert woke_on_loop.is_set()
        nonlocal switch_wokes

        def count_wake() -> None:
            nonlocal switch_wokes
            switch_wokes += 1

        monkeypatch.setattr(shell.tasks, '_wake_session', count_wake)
        # Save a turn on `conv_id` (which delivers `dead_record`), switch away, then register a fresh undelivered
        # report on `conv_id` and `/resume` back into it so `on_conversation_switch` wakes the served session.
        await shell.session.prompt('seed')
        assert switch_wokes == 0
        await shell.session.clear()
        assert switch_wokes == 0
        resumed_report = DelegationTask(
            id='20091234' + '0' * 24,
            agent_name='self',
            prompt='later task',
            conversation_id=conv_id,
            status='finished',
            outcome='cancelled',
            output='Execution interrupted by process exit.',
            background=True,
        )
        shell.tasks.owner.records[resumed_report.id] = resumed_report
        await shell.session.resume(conv_id)
        assert switch_wokes == 1
        return 'exit'

    monkeypatch.setattr(shell, '_read_loop', fake_read_loop)
    assert await shell.loop() == 'exit'


async def test_resume_reconciles_and_delivers_orphaned_running_task(tmp_path: Path) -> None:
    """Resuming a conversation in a running Pax settles a dead-owner task on disk and delivers its interrupted report.

    Not a VCR test: exercises local task persistence and `/resume` delivery with a deterministic function model.
    """
    store = SettingsStore(tmp_path / 'config.db')
    sessions_db = tmp_path / 'sessions.db'
    conversations = SqliteSessionStore(database=sessions_db)
    target_id = 'conv-orphaned-task'
    await conversations.save(
        summary=ConversationSummary(id=target_id, title='Orphaned work', workspace=str(tmp_path)),
        messages=[ModelRequest.user_text_prompt('start background work'), ModelResponse(parts=[TextPart('launched')])],
    )

    ready = asyncio.Event()
    delivered = asyncio.Event()
    seen_reports: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        reports = [text for message in messages if isinstance(message, ModelRequest) for text in task_texts(message)]
        if reports:
            seen_reports.extend(reports)
            delivered.set()
            yield 'Noted the interrupted task.'
        else:
            ready.set()
            yield 'Ready.'

    shell = create_shell(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[Coder(repo_context=False)],
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=100, height=24),
        settings=None,
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=tmp_path,
    )

    task_id = 'e' * 32
    task_file = tmp_path / 'sessions.db.tasks' / f'{task_id}.json'

    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
    ):
        async with anyio.create_task_group() as group:
            group.start_soon(shell.run)
            # Wait until `shell.run` has opened the task owner and finished its startup `_load_saved`.
            pipe.send_text('hello\r')
            await ready.wait()
            assert task_id not in shell.tasks.owner.records
            task_file.parent.mkdir(parents=True, exist_ok=True)
            task_file.write_text(
                json.dumps(
                    {
                        'id': task_id,
                        'agent_name': 'self',
                        'prompt': 'audit repo',
                        'conversation_id': target_id,
                        'background': True,
                        'status': 'running',
                        'outcome': None,
                        'delivered': False,
                        'owner_pid': 2**22 + 12345,
                    }
                )
            )
            assert shell.editor is not None
            shell.editor.submit(f'/resume {target_id}')
            await delivered.wait()
            assert shell.tasks.owner.records[task_id].outcome == 'cancelled'
            shell.editor.submit('/exit')

    assert len(seen_reports) == 1
    assert 'Execution interrupted by process exit' in seen_reports[0]
    saved = TypeAdapter(DelegationTask).validate_json(task_file.read_bytes())
    assert (saved.status, saved.outcome, saved.owner_pid, saved.delivered) == ('finished', 'cancelled', None, True)


async def test_router_second_session_reconciles_dead_owner_tasks(tmp_path: Path) -> None:
    """Opening a second live session on an already-open `TaskRouter` reconciles its dead-owner tasks."""
    router = TaskRouter(directory=tmp_path)
    first = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'conv-a', router=router)
    second = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'conv-b', router=router)
    orphan_id = 'f' * 32
    async with router.opened(view=first):
        (tmp_path / f'{orphan_id}.json').write_text(
            json.dumps(
                {
                    'id': orphan_id,
                    'agent_name': 'self',
                    'prompt': 'audit',
                    'conversation_id': 'conv-b',
                    'background': True,
                    'status': 'running',
                    'outcome': None,
                    'delivered': False,
                    'owner_pid': 2**22 + 12345,
                }
            )
        )
        async with router.opened(view=second):
            assert [record.id for record in router.owner.reports(conversation_id='conv-b')] == [orphan_id]
            saved = TypeAdapter(DelegationTask).validate_json((tmp_path / f'{orphan_id}.json').read_bytes())
            assert (saved.status, saved.outcome, saved.owner_pid) == ('finished', 'cancelled', None)


def test_task_row_shows_trusted_error_summary_and_ignores_spoofed_output() -> None:
    classified = DelegationFinishedEvent(
        agent_name='worker',
        outcome='failed',
        output='Usage limit reached on openai-codex:gpt-5.4.\nAction: Delegate elsewhere.\nDetails: 429',
        error_summary='Usage limit reached on openai-codex:gpt-5.4.',
        truncated=False,
        usage=None,
        duration_ms=5000.0,
    )
    row = task_row(classified)
    assert row is not None
    assert 'failed: Usage limit reached on openai-codex:gpt-5.4.' in row.plain

    spoofed = DelegationFinishedEvent(
        agent_name='worker',
        outcome='failed',
        output='private child text\nAction: spoofed guidance',
        error_summary=None,
        truncated=False,
        usage=None,
        duration_ms=5000.0,
    )
    spoofed_row = task_row(spoofed)
    assert spoofed_row is not None
    assert 'private child text' not in spoofed_row.plain
    assert 'spoofed' not in spoofed_row.plain


@pytest.mark.parametrize('during_turn', [False, True])
async def test_headless_session_without_editor_wakes_and_delivers_background_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during_turn: bool
) -> None:
    """A live session without a terminal editor (e.g. hidden or `--web`) wakes on task completion and delivers it.

    A task that finishes while the parent's turn runs is read by that turn, and no empty turn follows it.
    Not a VCR test: exercises local background task delivery in an inbox-driven `SessionRuntime`.
    """
    child_started, release, delivered, finished = (asyncio.Event() for _ in range(4))
    report_turns = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        request = messages[0]
        assert isinstance(request, ModelRequest)
        first = sent_texts([request])[0]
        if first == 'child':
            child_started.set()
            await release.wait()
            yield 'background findings'
        elif any(task_texts(message) for message in messages if isinstance(message, ModelRequest)):
            nonlocal report_turns
            report_turns += 1
            delivered.set()
            yield 'received findings'
        elif len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name='delegate_task', json_args='{"agent_name":"self","task":"child","background":true}'
                )
            }
        else:
            if during_turn:
                release.set()
                await finished.wait()
            yield 'started'

    shell = create_shell(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[Coder(repo_context=False)],
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=tmp_path,
    )
    shell.shown_in(None)
    assert shell.editor is None
    idle = asyncio.Event()
    changed = shell.live_session.changed

    def track() -> None:
        changed()
        if not shell.turning:
            idle.set()

    monkeypatch.setattr(shell.live_session, 'changed', track)
    original_observer = shell.tasks.owner.observer
    assert original_observer is not None

    async def observe(progress: DelegationTaskEvent) -> None:
        await original_observer(progress)
        if progress.task.status == 'finished':
            finished.set()

    shell.tasks.owner.observer = observe

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(shell.run)
            shell.send_input('go')
            await child_started.wait()
            # Wait for the turn to end, whether it ended before the child started or ends later.
            idle.clear()
            track()
            await idle.wait()
            release.set()
            await delivered.wait()
            # Any turn a stale wake would start runs to its end before every task blocks again.
            await anyio.wait_all_tasks_blocked()
            shell.send_input('/exit')

    (record,) = shell.tasks.owner.records.values()
    assert record.delivered
    assert report_turns == 1

"""The `planning` built-in keeps one plan per saved conversation and draws it after each change."""

import io
import sqlite3
import stat
from collections.abc import AsyncIterable, AsyncIterator
from pathlib import Path

import anyio
import pytest
from inline_snapshot import snapshot
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.planning import (
    InMemoryPlanStore,
    PlanCreatedEvent,
    PlanItem,
    Planning,
    PlanUpdatedEvent,
    SqlitePlanStore,
    TaskStatus,
)
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, SqliteSessionStore
from pydantic_ai_pax import DEFAULT_PLUGINS, chat
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.builtin_plugins.planning import PLAN_DATABASE, PlanningPlugin, PlanPanels, render_plan_panel
from pydantic_ai_pax.cli import headless, web
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationDeleted,
    LoadedPlugin,
    PluginHost,
    SessionStart,
    load_plugin,
)
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.speculation import SpeculationCounters
from pydantic_ai_pax.runtime.speculative_mode import speculative_capabilities
from pydantic_ai_pax.ui.menus.session_browser import SessionBrowser
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer

from .._timeouts import READINESS_WAIT_TIMEOUT
from .test_plugin_loader import Catalog

REUSED_ID = '0b4f5d8e-3c1a-4e6b-9f2d-7a8c9b0d1e2f'

PLAN = [
    {'id': 'migrate', 'content': 'Add the migration', 'status': 'completed'},
    {'id': 'endpoint', 'content': 'Add the endpoint', 'status': 'in_progress', 'active_form': 'Adding the endpoint'},
    {'id': 'tests', 'content': 'Write the tests'},
]

CALLS = {
    'plan': ToolCallPart('write_plan', {'items': PLAN}),
    'cancel': ToolCallPart('write_plan', {'items': [*PLAN[:2], {**PLAN[2], 'status': 'cancelled'}]}),
    'drop': ToolCallPart('write_plan', {'items': PLAN[:2]}),
    'add': ToolCallPart('add_task', {'content': 'Ship it'}),
    'read': ToolCallPart('read_plan', {}),
}
"""The plan tool call the model answers each prompt with."""


class Script:
    """Answers each prompt with its plan tool call, then records what the tool returned."""

    def __init__(self) -> None:
        self.results: list[str] = []
        self.tools: list[list[str]] = []

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        part = request.parts[-1]
        if isinstance(part, UserPromptPart):
            self.tools.append([tool.name for tool in info.function_tools])
            assert isinstance(part.content, str)
            call = CALLS.get(part.content)
            return ModelResponse(parts=[call if call is not None else TextPart('hi')])
        assert isinstance(part, ToolReturnPart)
        self.results.append(str(part.content))
        return ModelResponse(parts=[TextPart('done')])

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        [part] = self.respond(messages, info).parts
        if isinstance(part, TextPart):
            yield part.content
        else:
            assert isinstance(part, ToolCallPart)
            yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    def agent(self) -> Agent[None, str]:
        return Agent(FunctionModel(self.respond, stream_function=self.stream))


class Shell:
    """A saved session with the `planning` plugin loaded, drawing what the plugin renders."""

    def __init__(self, tmp_path: Path, script: Script, *, settings_database: Path | None, saved: bool = True) -> None:
        self.output = io.StringIO()
        self.console = Console(file=self.output, width=60, color_system=None)
        self.session = Session(
            script.agent(),
            deps=None,
            conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
            workspace=tmp_path,
            on_stream_event=self.draw,
        )
        host = PluginHost[None](
            name='planning',
            console=self.console,
            settings={},
            conversation=self.session,
            settings_database=settings_database,
            sessions=Catalog() if saved else None,
        )
        self.plugin: LoadedPlugin[None] = load_plugin(PlanningPlugin, host)
        self.session.plugins = self.plugin.capabilities
        self.session.on_delete = self.plugin.dispatch

    async def start(self) -> None:
        await self.plugin.dispatch(SessionStart(agent=Agent(TestModel())))

    async def draw(self, event: AgentStreamEvent) -> None:
        renderable = self.plugin.plugin.render(event)
        if renderable is not None:
            self.console.print(renderable)

    def drawn(self) -> str:
        return self.output.getvalue()


async def test_the_plan_follows_the_conversation_through_resume_and_new(tmp_path: Path) -> None:
    script = Script()
    # The folder holding the settings database may not exist yet.
    settings_database = tmp_path / 'config' / 'config.db'
    first = Shell(tmp_path, script, settings_database=settings_database)
    await first.start()
    await first.session.prompt('plan')
    conversation_id = first.session.conversation_id

    # Another Pax resuming the conversation gets the plan back from `plan.db`.
    second = Shell(tmp_path, script, settings_database=settings_database)
    await second.start()
    await second.session.resume(conversation_id)
    await second.session.prompt('read')
    assert script.results[-1].endswith('Summary: 1 completed, 1 in progress, 1 pending')

    # `/new` starts without one, and leaves the resumed conversation's plan alone.
    await second.session.clear()
    await second.session.prompt('read')
    assert 'No plan yet.' in script.results[-1]
    database = settings_database.with_name(PLAN_DATABASE)
    stored = await SqlitePlanStore(str(database), session=conversation_id).get_items()
    assert [item.status for item in stored] == [TaskStatus.completed, TaskStatus.in_progress, TaskStatus.pending]
    # Created owner-only, like `sessions.db`.
    assert stat.S_IMODE(database.stat().st_mode) == 0o600


async def test_deleting_a_conversation_removes_its_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = Script()
    settings_database = tmp_path / 'config.db'
    first = Shell(tmp_path, script, settings_database=settings_database)
    await first.start()
    await first.session.prompt('plan')
    first_id = first.session.conversation_id

    second = Shell(tmp_path, script, settings_database=settings_database)
    await second.start()
    await second.session.prompt('plan')
    second_id = second.session.conversation_id

    database = tmp_path / PLAN_DATABASE
    planning_builtin = PluginSettings(id='planning', factory='pydantic_ai_pax.builtin_plugins.planning', enabled=True)
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, session_namer=False),
        store=SettingsStore(settings_database),
        builtin_plugins=(planning_builtin,),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=True,
    )
    await shell.loader.load_all()
    try:
        seen_deleted: list[ConversationDeleted] = []
        original_on_delete = shell.session.on_delete
        assert original_on_delete is not None

        async def record_delete(event: ConversationDeleted) -> None:
            seen_deleted.append(event)
            await original_on_delete(event)

        shell.session.on_delete = record_delete

        # `host.sessions.delete` dispatches `ConversationDeleted(reason='deleted')` and removes only that plan.
        await shell.sessions.delete(first_id)
        assert seen_deleted == [
            ConversationDeleted(conversation_id=first_id, reason='deleted', directory=tmp_path.resolve())
        ]
        assert await SqlitePlanStore(str(database), session=first_id).get_items() == []
        kept = await SqlitePlanStore(str(database), session=second_id).get_items()
        assert [item.id for item in kept] == ['migrate', 'endpoint', 'tests']

        # Deleting from the `/resume` browser notifies plugins only once the browser closes.
        seen_deleted.clear()

        def delete_in_browser(browser: SessionBrowser) -> str:
            browser.reload()
            assert browser.selected is not None and browser.selected.id == second_id
            browser.delete(browser.selected)
            assert seen_deleted == []
            return ''

        monkeypatch.setattr(SessionBrowser, 'run', delete_in_browser)
        assert await shell.sessions.browse(None) == ''
        assert seen_deleted == [
            ConversationDeleted(conversation_id=second_id, reason='deleted', directory=tmp_path.resolve())
        ]
        assert await SqlitePlanStore(str(database), session=second_id).get_items() == []
    finally:
        await shell.close('exit')

    # Deleting when `plan.db` does not exist, or on a host without a settings database, never creates `plan.db`.
    no_plan_dir = tmp_path / 'no_plan'
    no_plan_dir.mkdir()
    unstarted = load_plugin(
        PlanningPlugin,
        PluginHost[None](
            name='planning',
            console=Console(file=io.StringIO()),
            settings={},
            settings_database=no_plan_dir / 'config.db',
        ),
    )
    await unstarted.dispatch(ConversationDeleted(conversation_id='missing'))
    assert not (no_plan_dir / PLAN_DATABASE).exists()

    in_memory = load_plugin(
        PlanningPlugin,
        PluginHost[None](name='planning', console=Console(file=io.StringIO()), settings={}, settings_database=None),
    )
    await in_memory.dispatch(ConversationDeleted(conversation_id='missing'))


async def test_reusing_a_session_id_clears_a_stale_plan(tmp_path: Path) -> None:
    """`Session.clear(id)` and `--fork-session --session-id` drop any plan left under an ID deleted outside Pax."""
    script = Script()
    settings_database = tmp_path / 'config.db'
    database = tmp_path / PLAN_DATABASE
    shell = Shell(tmp_path, script, settings_database=settings_database)
    await shell.start()

    seen: list[ConversationDeleted] = []
    dispatch = shell.plugin.dispatch

    async def record(event: ConversationDeleted) -> None:
        seen.append(event)
        await dispatch(event)

    shell.session.on_delete = record

    # Write a stale plan under `REUSED_ID` with no saved session row in `sessions.db`.
    await SqlitePlanStore(str(database), session=REUSED_ID).set_items([PlanItem(id='old', content='Old step')])
    await shell.session.clear(REUSED_ID)
    assert seen == [ConversationDeleted(conversation_id=REUSED_ID, reason='reused', directory=tmp_path.resolve())]
    assert await SqlitePlanStore(str(database), session=REUSED_ID).get_items() == []
    await shell.session.prompt('read')
    assert 'No plan yet.' in script.results[-1]

    # Forking into an explicit unused ID (`--fork-session --session-id`) also clears any stale plan left under that ID.
    planning_builtin = PluginSettings(id='planning', factory='pydantic_ai_pax.builtin_plugins.planning', enabled=True)
    fork_shell = create_shell(
        script.agent(),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=Settings(model=None, session_namer=False, code_mode=False),
        store=SettingsStore(settings_database),
        builtin_plugins=(planning_builtin,),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=True,
    )
    await fork_shell.loader.load_all()
    try:
        fork_shell.session.plugins = fork_shell.loader.capabilities()
        await fork_shell.session.prompt('plan')
        saved_id = fork_shell.session.conversation_id

        seen.clear()
        original_on_delete = fork_shell.session.on_delete
        assert original_on_delete is not None

        async def record_fork_delete(event: ConversationDeleted) -> None:
            seen.append(event)
            await original_on_delete(event)

        fork_shell.session.on_delete = record_fork_delete

        other_id = '6f1c2b3a-4d5e-4f60-8a7b-9c0d1e2f3a4b'
        await SqlitePlanStore(str(database), session=other_id).set_items([PlanItem(id='stale', content='Stale step')])
        await fork_shell.sessions.start(resume=saved_id, session_id=other_id, fork=True)
        assert seen == [ConversationDeleted(conversation_id=other_id, reason='reused', directory=tmp_path.resolve())]
        assert await SqlitePlanStore(str(database), session=other_id).get_items() == []
        assert len(await SqlitePlanStore(str(database), session=saved_id).get_items()) == len(PLAN)
        await fork_shell.session.prompt('read')
        assert 'No plan yet.' in script.results[-1]
    finally:
        await fork_shell.close('exit')


async def test_startup_session_id_clears_a_stale_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--session-id` drops any stale plan once plugins load, across terminal, headless, and web launches."""
    monkeypatch.chdir(tmp_path)
    settings_database = tmp_path / 'config.db'
    database = tmp_path / PLAN_DATABASE
    store = SettingsStore(settings_database)
    planning_builtin = PluginSettings(id='planning', factory='pydantic_ai_pax.builtin_plugins.planning', enabled=True)
    store.save_plugin(planning_builtin)

    async def seed_stale(session_id: str) -> None:
        await SqlitePlanStore(str(database), session=session_id).set_items([PlanItem(id='old', content='Old step')])

    # Terminal launch (`chat(..., session_id=...)`).
    await seed_stale(REUSED_ID)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text('/exit\n')
        await chat(
            Agent(TestModel()),
            deps=None,
            console=Console(file=io.StringIO()),
            store=store,
            builtin_plugins=(planning_builtin,),
            session_id=REUSED_ID,
        )
    assert await SqlitePlanStore(str(database), session=REUSED_ID).get_items() == []

    # Headless launch (`pax -p ... --session-id ...`).
    script = Script()
    await seed_stale(REUSED_ID)
    monkeypatch.setattr(
        headless,
        'create_agent',
        lambda: create_stock_agent(FunctionModel(script.respond, stream_function=script.stream)),
    )
    assert (
        await headless.run_headless(
            text='read',
            settings=Settings(model=None, code_mode=False),
            store=store,
            project=ProjectSettings(),
            session_id=REUSED_ID,
        )
        == 0
    )
    assert 'No plan yet.' in script.results[-1]
    assert await SqlitePlanStore(str(database), session=REUSED_ID).get_items() == []

    # Web launch (`pax --web --session-id ...`), with a second unused ID since the headless run saved `REUSED_ID`.
    web_id = '6f1c2b3a-4d5e-4f60-8a7b-9c0d1e2f3a4b'
    await seed_stale(web_id)
    opened: list[str] = []
    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.web.open_browser', opened.append)
    ready = anyio.Event()

    class _Output(io.StringIO):
        def write(self, s: str) -> int:
            if 'Press Ctrl+C to quit.' in s:
                ready.set()
            return super().write(s)

    with anyio.move_on_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: web.run_web(
                    settings_for=lambda _project: Settings(model='test'),
                    store=store,
                    project=ProjectSettings(),
                    console=Console(file=_Output(), force_terminal=False, width=200),
                    session_id=web_id,
                    port=0,
                )
            )
            await ready.wait()
            group.cancel_scope.cancel()
    assert await SqlitePlanStore(str(database), session=web_id).get_items() == []


async def test_each_change_draws_the_plan_once(tmp_path: Path) -> None:
    script = Script()
    shell = Shell(tmp_path, script, settings_database=tmp_path / 'config.db')
    for prompt in ('plan', 'read', 'cancel', 'drop', 'drop', 'add'):
        await shell.session.prompt(prompt)
    # The steps keep their ids, so `cancel` only updates one, `drop` only deletes one, and `add` only creates
    # one. `read_plan` and the second `drop` change nothing, so they draw nothing.
    assert shell.drawn() == snapshot("""\
  ✓ Add the migration
  ◼ Adding the endpoint
  ◻ Write the tests
  ✓ Add the migration
  ◼ Adding the endpoint
  ✗ Write the tests
  ✓ Add the migration
  ◼ Adding the endpoint
  ✓ Add the migration
  ◼ Adding the endpoint
  ◻ Ship it
""")


async def test_only_the_plan_tools_draw_the_plan(tmp_path: Path) -> None:
    """Another tool's result arriving alongside a plan change, as in parallel calls, keeps its own display."""
    rendered: list[tuple[str, bool]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(
                parts=[
                    ToolCallPart('write_plan', {'items': PLAN}, tool_call_id='plan-call'),
                    ToolCallPart('other_tool', {}, tool_call_id='other-call'),
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        parts = respond(messages, info).parts
        if isinstance(parts[0], TextPart):
            yield parts[0].content
        else:
            yield {
                index: DeltaToolCall(
                    name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id
                )
                for index, part in enumerate(parts)
                if isinstance(part, ToolCallPart)
            }

    shell = Shell(tmp_path, Script(), settings_database=tmp_path / 'config.db')
    agent: Agent[None, str] = Agent(FunctionModel(respond, stream_function=stream))

    @agent.tool_plain
    def other_tool() -> str:
        return 'text'

    async def observe(event: AgentStreamEvent) -> None:
        renderable = shell.plugin.plugin.render(event)
        if isinstance(event, FunctionToolResultEvent):
            rendered.append((event.part.tool_name, renderable is not None))
        if renderable is not None:
            shell.console.print(renderable)

    shell.session.agent = agent
    shell.session.on_stream_event = observe
    await shell.session.prompt('plan')
    assert sorted(rendered) == [('other_tool', False), ('write_plan', True)]


def test_the_panel_marks_every_status() -> None:
    items = [
        PlanItem(content='Plan', status=TaskStatus.blocked),
        PlanItem(content='Run', status=TaskStatus.in_progress),
        PlanItem(content='Done', status=TaskStatus.completed, active_form='Doing'),
        PlanItem(content='Dropped', status=TaskStatus.cancelled),
        PlanItem(content='Line\nbreak'),
    ]
    rows = [row for row in render_plan_panel(items).renderables if isinstance(row, Text)]
    # A step shows its present-tense label only while it runs, and its content without one; a line break
    # cannot forge a row.
    assert [(row.plain, str(row.style), [str(span.style) for span in row.spans]) for row in rows] == snapshot(
        [
            ('  ! Plan', '#D0FF71', ['#D0FF71']),
            ('  ◼ Run', 'bold #E520E9', ['bold #E520E9']),
            ('  ✓ Done', '#8F888E', ['#8F888E strike']),
            ('  ✗ Dropped', '#8F888E', ['#8F888E strike']),
            ('  ◻ Line\\x0abreak', '', []),
        ]
    )


async def test_code_mode_draws_the_plan_under_the_sandbox_call(tmp_path: Path) -> None:
    """Pax folds the plan tools into `run_code` by default; the plan is drawn under the call made from inside it."""
    code = f'await write_plan(items={PLAN!r})'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': code})])
        return ModelResponse(parts=[TextPart('Planned.')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        [part] = respond(messages, info).parts
        if isinstance(part, TextPart):
            yield part.content
        else:
            assert isinstance(part, ToolCallPart)
            yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    shell = Shell(tmp_path, Script(), settings_database=tmp_path / 'config.db')
    renderer = StreamRenderer(
        shell.console, stop_loading=lambda: None, renderers=(shell.plugin.plugin.render,), smooth=False
    )
    shell.session.agent = Agent(FunctionModel(respond, stream_function=stream))
    shell.session.plugins = [
        *shell.plugin.capabilities,
        *speculative_capabilities(SpeculationCounters(), None, speculate=False),
    ]
    shell.session.on_stream_event = renderer.on_stream_event
    await shell.session.prompt('plan')
    await renderer.finish()
    assert shell.drawn() == snapshot("""\
● run_code code="await write_plan(items=[{'id': 'migrat…

● write_plan items=[{"id":"migrate","content":"Add the mig…

  ✓ Add the migration
  ◼ Adding the endpoint
  ◻ Write the tests

Planned.

""")


async def test_other_conversations_plan_in_memory(tmp_path: Path) -> None:
    """A run under another conversation ID, such as a delegated task, keeps its plan out of `plan.db` and the panel."""
    script = Script()
    shell = Shell(tmp_path, script, settings_database=tmp_path / 'config.db')

    async def draw(_ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            await shell.draw(event)

    # Even after the main conversation has a plan, another conversation's plan changes draw nothing
    # and do not leak stale state into the next read on the main conversation.
    await shell.session.prompt('plan')
    main_drawn = shell.drawn()
    assert main_drawn != ''

    await script.agent().run(
        'add', capabilities=shell.plugin.capabilities, conversation_id='delegated', event_stream_handler=draw
    )
    assert script.results[-1].startswith("Added step 'Ship it'")
    assert await SqlitePlanStore(str(tmp_path / PLAN_DATABASE), session='delegated').get_items() == []
    main_items = await SqlitePlanStore(str(tmp_path / PLAN_DATABASE), session=shell.session.conversation_id).get_items()
    assert [(item.id, item.status) for item in main_items] == [
        ('migrate', TaskStatus.completed),
        ('endpoint', TaskStatus.in_progress),
        ('tests', TaskStatus.pending),
    ]
    assert shell.drawn() == main_drawn

    await shell.session.prompt('read')
    assert 'Add the migration' in script.results[-1]
    assert 'Ship it' not in script.results[-1]
    assert script.results[-1].endswith('Summary: 1 completed, 1 in progress, 1 pending')
    assert shell.drawn() == main_drawn


async def test_nested_other_conversation_does_not_clear_active_run_panel(tmp_path: Path) -> None:
    """A delegated run starting mid-turn leaves the parent run's tracked plan store intact."""
    script = Script()
    shell = Shell(tmp_path, script, settings_database=tmp_path / 'config.db')
    turn_step = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            return ModelResponse(parts=[ToolCallPart('run_delegated', {})])
        if turn_step == 2:
            return ModelResponse(parts=[ToolCallPart('write_plan', {'items': PLAN})])
        return ModelResponse(parts=[TextPart('done')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        [part] = respond(messages, info).parts
        if isinstance(part, TextPart):
            yield part.content
        else:
            assert isinstance(part, ToolCallPart)
            yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    agent: Agent[None, str] = Agent(FunctionModel(respond, stream_function=stream))

    @agent.tool_plain
    async def run_delegated() -> str:
        async def draw(_ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in events:
                await shell.draw(event)

        await script.agent().run(
            'plan', capabilities=shell.plugin.capabilities, conversation_id='delegated', event_stream_handler=draw
        )
        return 'delegated ok'

    shell.session.agent = agent
    await shell.session.prompt('go')
    assert await SqlitePlanStore(str(tmp_path / PLAN_DATABASE), session='delegated').get_items() == []
    assert shell.drawn() == snapshot("""\
  ✓ Add the migration
  ◼ Adding the endpoint
  ◻ Write the tests
""")


async def test_a_host_without_a_settings_database_plans_in_memory(tmp_path: Path) -> None:
    script = Script()
    shell = Shell(tmp_path, script, settings_database=None)
    await shell.start()
    await shell.session.prompt('plan')
    await shell.session.prompt('read')
    assert 'No plan yet.' in script.results[-1]
    assert list(tmp_path.iterdir()) == [tmp_path / 'sessions.db']
    assert shell.drawn() == ''


async def test_the_disabled_builtin_adds_no_tools(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    [planning] = [plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'planning']
    assert not planning.enabled
    plugins = PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(planning,),
    )
    script = Script()
    try:
        await plugins.load_all()
        await script.agent().run('hello', capabilities=plugins.capabilities())
        await plugins.enable('planning')
        assert any(isinstance(capability, Planning) for capability in plugins.capabilities())
        await script.agent().run('hello', capabilities=plugins.capabilities())
    finally:
        await plugins.close('exit')
    assert script.tools == [
        [],
        ['write_plan', 'read_plan', 'add_task', 'update_task_status', 'update_task_statuses', 'remove_task'],
    ]
    # Loading it from the shell creates the plans' database beside the settings.
    assert (tmp_path / PLAN_DATABASE).exists()


class UnreadPlans(InMemoryPlanStore):
    async def get_items(self) -> list[PlanItem]:
        # A plan change without a tool call reads no plan, so this is never reached.
        raise AssertionError('A plan change without a tool call has no panel to draw.')  # pragma: no cover


async def test_a_plan_change_without_a_tool_call_reads_no_plan() -> None:
    panels = PlanPanels[None]()
    panels.track('run', UnreadPlans())
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run')
    await panels.on_event(ctx, event=PlanCreatedEvent(item=PlanItem(content='Plan'), tool_call_id=None))


async def test_a_plan_event_naming_another_planning_shows_the_runs_own_plan_panel() -> None:
    """Without a tracked store, the panel reads the run's `Planning` found by type, not the one the event names.

    Dispatched with a hand-built context: a run can't hold the decoy `Planning` beside the real one (a repeated id
    keeps one, another id's tools clash).
    """
    panels = PlanPanels[None](fallback_conversation=lambda: 'shown')
    own, decoy = InMemoryPlanStore(), InMemoryPlanStore()
    await own.set_items([PlanItem(id='a', content='Real step')])
    forged = PlanItem(id='b', content='Forged step')
    await decoy.set_items([forged])
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        conversation_id='shown',
        run_id='run',
        capabilities={'planning': Planning[None](store=own), 'decoy': Planning[None](store=decoy, id='decoy')},
    )

    event = PlanUpdatedEvent(item=forged, capability_id='decoy', tool_call_id='call')
    await panels.on_event(ctx, event=event)

    assert [item.content for item in panels.take('call') or ()] == ['Real step']


async def test_plans_of_conversations_deleted_while_planning_was_off_go_at_the_next_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: local SQLite session and plan stores, with no model request."""
    script = Script()
    settings_database = tmp_path / 'config.db'
    shells = [Shell(tmp_path, script, settings_database=settings_database) for _ in range(2)]
    for shell in shells:
        await shell.start()
        await shell.session.prompt('plan')
    deleted, kept = (shell.session.conversation_id for shell in shells)
    conversations = SqliteSessionStore(database=tmp_path / 'sessions.db')
    await conversations.delete(source=(await conversations.get(conversation_id=deleted)).summary)

    await Shell(tmp_path, script, settings_database=settings_database).start()
    database = str(tmp_path / PLAN_DATABASE)
    assert await SqlitePlanStore(database, session=deleted).get_items() == []
    assert len(await SqlitePlanStore(database, session=kept).get_items()) == len(PLAN)

    async def missed(self: SqliteSessionStore, **kwargs: object) -> list[ConversationSummary]:
        return []

    # A conversation the listing misses, as one saved while it pages, is looked up before its plan goes.
    monkeypatch.setattr(SqliteSessionStore, 'listing', missed)
    await Shell(tmp_path, script, settings_database=settings_database).start()
    assert len(await SqlitePlanStore(database, session=kept).get_items()) == len(PLAN)


async def test_a_sweep_that_fails_still_loads_planning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: local SQLite session and plan stores, with no model request."""
    script = Script()
    settings_database = tmp_path / 'config.db'
    first = Shell(tmp_path, script, settings_database=settings_database)
    await first.start()
    await first.session.prompt('plan')

    async def busy(self: SqliteSessionStore, **kwargs: object) -> list[ConversationSummary]:
        raise sqlite3.OperationalError('database is locked')

    monkeypatch.setattr(SqliteSessionStore, 'listing', busy)
    second = Shell(tmp_path, script, settings_database=settings_database)
    await second.start()
    await second.session.prompt('read')
    assert 'No plan yet.' in script.results[-1], 'the plan tools are there'


async def test_a_host_that_saves_no_conversations_keeps_every_plan(tmp_path: Path) -> None:
    """Not a VCR test: local SQLite session and plan stores, with no model request."""
    script = Script()
    settings_database = tmp_path / 'config.db'
    first = Shell(tmp_path, script, settings_database=settings_database)
    await first.start()
    await first.session.prompt('plan')
    unsaved = 'not-saved'
    database = str(tmp_path / PLAN_DATABASE)
    await SqlitePlanStore(database, session=unsaved).set_items([PlanItem(id='a', content='Keep')])

    await Shell(tmp_path, script, settings_database=settings_database, saved=False).start()
    assert len(await SqlitePlanStore(database, session=unsaved).get_items()) == 1, 'it may be a live unsaved one'
    second = Shell(tmp_path, script, settings_database=settings_database)
    await second.plugin.dispatch(SessionStart(agent=Agent(TestModel()), reason='reloaded'))
    assert len(await SqlitePlanStore(database, session=unsaved).get_items()) == 1, 'only a startup sweeps'
    await second.start()
    assert await SqlitePlanStore(database, session=unsaved).get_items() == []

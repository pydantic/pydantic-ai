"""Plan mode in Pax: `/plan`, `Shift+Tab`, status indicator, plan panel, Code Mode mount, and approval flow."""

import io
import stat
from collections.abc import AsyncIterable, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from pydantic_ai import Agent, AgentStreamEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls, LocalWorkspace, PrefixTools
from pydantic_ai.messages import (
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolApproved, ToolDenied
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserRequest, AskUserResponse
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_harness.plan_mode import (
    DEFAULT_PLAN_MODE_INSTRUCTIONS,
    EXIT_PLAN_MODE_TOOL_NAME,
    PlanApprovalDecision,
    PlanApprovalRequest,
    PlanMode,
    PlanModeGuard,
    plan_approval_ask,
)
from pydantic_ai_harness.planning import InMemoryPlanStore, Planning, SqlitePlanStore
from pydantic_ai_pax.builtin_plugins.ask_user_menu import AskUserPlugin, TerminalAnswerer, terminal_plan_approver
from pydantic_ai_pax.builtin_plugins.planning import PLAN_DATABASE
from pydantic_ai_pax.builtin_plugins.web import WebPlugin
from pydantic_ai_pax.builtin_plugins.web.live import BrowserAnswerer
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, TurnStart, load_plugin
from pydantic_ai_pax.plugins.process_plugins import LiveRuntime, handling
from pydantic_ai_pax.runtime.permissions import (
    PLAN_APPROVAL_WAIT,
    PLAN_UNANSWERED,
    ApprovalHandler,
    approval_handler,
    ask_call_approvals,
    is_capability,
)
from pydantic_ai_pax.runtime.plan_mode import (
    APPROVE,
    EXTERNALLY_MANAGED,
    PROMPT,
    REVISE,
    SUBCOMMANDS,
    USAGE,
    SessionPlanMode,
    has_plan_mode_guard,
    has_planning_capability,
    plan_approval_decision,
    plan_approval_question,
    plan_summary_shown_in_full,
)
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.speculation import SpeculationCounters
from pydantic_ai_pax.runtime.speculative_mode import speculative_capabilities
from pydantic_ai_pax.ui.menus.question_menu import QuestionMenu
from pydantic_ai_pax.ui.prompt.image_input import ImageInput
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.status import Status
from tests._timeouts import READINESS_WAIT_TIMEOUT


def _streamed(respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse]) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        response = respond(messages, info)
        for index, part in enumerate(response.parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    return FunctionModel(respond, stream_function=stream)


def _shell(
    tmp_path: Path,
    agent: Agent[None, str] | None = None,
    *,
    load_plugins: bool = False,
    builtin_plugins: Sequence[PluginSettings] = (),
    console: Console | None = None,
    settings: Settings | None = None,
) -> tuple[SessionRuntime[None, str], io.StringIO]:
    output = io.StringIO()
    con = console or Console(file=output, width=100, color_system=None)
    store = SettingsStore(tmp_path / 'config.db')
    shell = create_shell(
        agent or Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=con,
        settings=settings or Settings(model=None, code_mode=False),
        store=store,
        builtin_plugins=builtin_plugins,
        project=ProjectSettings(),
        headless=True,
        load_plugins=load_plugins,
        workspace=tmp_path,
        signals=False,
    )
    return shell, output


def _plan_request(summary: str = '1. Inspect code\n2. Write tests') -> PlanApprovalRequest:
    return PlanApprovalRequest(
        call=ToolCallPart(EXIT_PLAN_MODE_TOOL_NAME, {'summary': summary}, tool_call_id='plan-call-1'),
        summary=summary,
    )


async def test_plan_mode_off_by_default_and_command_toggles(tmp_path: Path) -> None:
    seen_tools: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        seen_tools.append([tool.name for tool in info.function_tools])
        return ModelResponse(parts=[TextPart('hi')])

    shell, _ = _shell(tmp_path, Agent(_streamed(respond)))
    assert shell.plan_mode.active is False
    assert shell.status.plan_mode() is False
    assert 'plan mode' not in shell.status.text()

    # Running with plan mode off adds zero plan-mode or planning tools/instructions.
    shell.session.plugins = shell.run_plugins()
    result = await shell.session.prompt('hello')
    assert EXIT_PLAN_MODE_TOOL_NAME not in seen_tools[0]
    assert 'write_plan' not in seen_tools[0]
    requests = [msg for msg in result.all_messages() if isinstance(msg, ModelRequest)]
    assert all(DEFAULT_PLAN_MODE_INSTRUCTIONS not in (req.instructions or '') for req in requests)
    # Plan mode's instruction block, under its id now and the one earlier versions used.
    plan_baselines = [
        ip
        for req in requests
        for part in req.parts
        if isinstance(part, InstructionBaselinePart)
        for ip in part.instructions
        if str(ip.id) in ('capability:plan_mode', 'capability:plan_mode:mode')
    ]
    plan_deltas = [
        part
        for req in requests
        for part in req.parts
        if isinstance(part, InstructionDeltaPart) and str(part.id) == 'capability:plan_mode'
    ]
    assert plan_baselines == []
    assert plan_deltas == []

    # `/plan` subcommands, toggling, completions, and invalid args.
    cmd = shell.commands.get('plan')
    assert cmd is not None
    assert cmd.during_turn is True
    assert cmd.args_during_turn is True
    assert cmd.complete is not None
    assert tuple(cmd.complete([])) == SUBCOMMANDS
    assert tuple(cmd.complete(['o'])) == SUBCOMMANDS
    assert tuple(cmd.complete(['on', 'extra'])) == ()

    assert 'Plan mode is off' in await shell.commands.execute_async('/plan status')
    assert 'Plan mode on' in await shell.commands.execute_async('/plan')
    assert shell.plan_mode.active is True
    assert 'Plan mode is on' in await shell.commands.execute_async('/plan status')
    assert 'Plan mode off' in await shell.commands.execute_async('/plan')
    assert shell.plan_mode.active is False
    assert 'Plan mode on' in await shell.commands.execute_async('/plan on')
    assert shell.plan_mode.active is True
    assert 'Plan mode off' in await shell.commands.execute_async('/plan off')
    assert shell.plan_mode.active is False
    with pytest.raises(ValueError, match=USAGE.replace('[', r'\[').replace('|', r'\|').replace(']', r'\]')):
        await shell.commands.execute_async('/plan bogus')


def test_status_row_shows_plan_mode_in_accent_and_restores_permissions() -> None:
    active = False
    status = Status(permissions=lambda: 'full', plan_mode=lambda: active)
    assert (theme.WARNING, 'full access') in status.toolbar()
    assert 'plan mode' not in status.text()

    active = True
    assert (theme.ACCENT, 'plan mode') in status.toolbar()
    assert 'full access' not in status.text()

    active = False
    assert (theme.WARNING, 'full access') in status.toolbar()


async def test_shift_tab_toggles_plan_mode_and_reports_input_action(tmp_path: Path) -> None:
    shell, _ = _shell(tmp_path)
    ready = anyio.Event()

    class Output(io.StringIO):
        def write(self, text: str) -> int:
            if 'Hello command' in text:
                ready.set()
            return super().write(text)

    commands = Commands()
    commands.register(Command(name='help', description='Help command', handler=lambda _args: 'help'))
    commands.register(Command(name='hello', description='Hello command', handler=lambda _args: 'hello'))
    console = Console(file=Output(), force_terminal=True, width=100, height=24, color_system=None)

    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
    ):
        prompt = LivePrompt(
            console=console,
            commands=commands,
            history=InMemoryHistory(),
            images=ImageInput(),
            interrupts=Interrupts(signals=False),
            toolbar=lambda: shell.status.toolbar(width=100),
            toggle_plan_mode=shell.plan_mode.toggle,
        )
        async with prompt.opened():
            # With no completion list open, Shift+Tab toggles plan mode.
            assert prompt.calibration.input_action('backtab') == 'toggle plan mode'
            prompt.feed('backtab')
            assert shell.plan_mode.active is True
            assert 'Plan mode on' in prompt.notice
            prompt.feed('backtab')
            assert shell.plan_mode.active is False
            assert 'Plan mode off' in prompt.notice

            # With an open completion list, Shift+Tab cycles completions backwards without toggling plan mode.
            pipe.send_text('/he')
            await ready.wait()
            assert prompt.calibration.input_action('backtab') == 'complete'
            prompt.feed('backtab')
            assert shell.plan_mode.active is False
            prompt.feed('enter')
            assert prompt.buffer.text == '/hello'
            assert prompt.calibration.input_action('backtab') == 'toggle plan mode'

    # Without `toggle_plan_mode`, `LivePrompt` keeps reverse completion.
    plain = LivePrompt(
        console=Console(file=io.StringIO(), width=100, color_system=None),
        commands=Commands(),
        history=InMemoryHistory(),
        images=ImageInput(),
        interrupts=Interrupts(signals=False),
        toolbar=lambda: [],
    )
    assert plain.calibration.input_action('backtab') == 'complete'


async def test_plan_approval_question_and_decisions() -> None:
    short = _plan_request('1. Do A\n2. Do B')
    assert plan_summary_shown_in_full(short) is True
    q = plan_approval_question(short)
    assert '1. Do A' in q.questions[0].question
    assert [opt.label for opt in q.questions[0].options] == [APPROVE, REVISE]

    empty = _plan_request('')
    assert plan_summary_shown_in_full(empty) is True
    assert plan_approval_question(empty).questions[0].question == PROMPT

    long_summary = 'x' * 700
    long_req = _plan_request(long_summary)
    assert plan_summary_shown_in_full(long_req) is False
    assert plan_approval_question(long_req).questions[0].question.endswith('…')

    assert plan_approval_decision(AskUserResponse(cancelled=True)) == PlanApprovalDecision(approved=False)
    assert plan_approval_decision(AskUserResponse(answers=())) == PlanApprovalDecision(approved=False)
    assert plan_approval_decision(
        AskUserResponse(answers=(AskUserAnswer(header='Approve plan?', selected=(APPROVE,)),))
    ) == PlanApprovalDecision(approved=True)
    assert plan_approval_decision(
        AskUserResponse(answers=(AskUserAnswer(header='Approve plan?', selected=(REVISE,)),))
    ) == PlanApprovalDecision(approved=False)
    assert plan_approval_decision(
        AskUserResponse(answers=(AskUserAnswer(header='Approve plan?', custom_answer='Add migration'),))
    ) == PlanApprovalDecision(approved=False, feedback='Add migration')


async def test_terminal_answerer_plan_approval_picker_and_composer(tmp_path: Path) -> None:
    del tmp_path
    output = io.StringIO()
    console = Console(file=output, width=100, color_system=None)
    live = LiveRuntime(
        live_id='plan-live',
        host=PluginHost[None](name='test', console=console, settings={}),
        running=lambda: True,
    )

    @asynccontextmanager
    async def full_screen():
        yield

    # 1. Picker path with long summary prints full preamble above the menu and reports `PLAN_APPROVAL_WAIT`.
    seen_menus: list[QuestionMenu] = []
    picker_waiting: list[str | None] = []

    def run_menu(menu: QuestionMenu) -> tuple[str, ...]:
        seen_menus.append(menu)
        picker_waiting.append(live.waiting_for)
        return (APPROVE,)

    answerer = TerminalAnswerer(full_screen=full_screen, console=console, runner=run_menu)
    approver = terminal_plan_approver(answerer)
    long_req = _plan_request('step ' * 150)
    with handling(live):
        assert await approver(long_req) == PlanApprovalDecision(approved=True)
    assert 'Proposed plan:' in output.getvalue()
    assert len(seen_menus) == 1
    assert picker_waiting == [PLAN_APPROVAL_WAIT]
    assert live.waiting_for is None

    # 2. Composer path sets `approval=True` so generic Enter never approves, and reports `PLAN_APPROVAL_WAIT`.
    composer_calls: list[tuple[bool, bool, str | None]] = []

    async def composer(request: AskUserRequest, /, *, approval: bool, preamble: object) -> AskUserResponse:
        del request
        composer_calls.append((approval, preamble is not None, live.waiting_for))
        return AskUserResponse(answers=(AskUserAnswer(header='Approve plan?', custom_answer='Refine step 2'),))

    composer_answerer = TerminalAnswerer(full_screen=full_screen, console=console, composer=composer)
    with handling(live):
        decision = await terminal_plan_approver(composer_answerer)(_plan_request('short summary'))
    assert decision == PlanApprovalDecision(approved=False, feedback='Refine step 2')
    assert composer_calls == [(True, False, PLAN_APPROVAL_WAIT)]
    assert live.waiting_for is None


async def test_browser_answerer_and_web_plugin_plan_approval(tmp_path: Path) -> None:
    published: list[object] = []
    asked = anyio.Event()
    live = LiveRuntime(
        live_id='plan-live',
        host=PluginHost[None](name='test', console=Console(file=io.StringIO(), color_system=None), settings={}),
        running=lambda: True,
    )
    waiting_for: list[str | None] = []

    def publish(message: object, session: str | None) -> None:
        del session
        published.append(message)
        asked.set()

    answerer = BrowserAnswerer(publish=publish, terminal=None)

    async def reply_later() -> None:
        await asked.wait()
        waiting_for.append(live.waiting_for)
        req_id = answerer.questions[0].id
        answerer.reply(req_id, [AskUserAnswer(header='Approve plan?', selected=(APPROVE,))])

    decision: PlanApprovalDecision | None = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(reply_later)
        with handling(live):
            decision = await answerer.approve_plan(_plan_request('plan via web'))
    assert decision == PlanApprovalDecision(approved=True)
    assert answerer.questions == []
    assert waiting_for == [PLAN_APPROVAL_WAIT]
    assert live.waiting_for is None

    # `ask_call_approvals` skips `exit_plan_mode` requests held by `PlanMode`.
    held_plan = DeferredToolRequests(
        approvals=[ToolCallPart(EXIT_PLAN_MODE_TOOL_NAME, {'summary': 's'}, tool_call_id='p1')],
        metadata={'p1': {'plan_mode': {'summary': 's'}}},
    )
    assert await ask_call_approvals(held_plan, lambda _call: _fail_call()) is None

    # `WebPlugin` wires both permission and plan approvals into its `ApprovalHandler`.
    session = Session(Agent(TestModel()), deps=None, workspace=tmp_path)
    host = PluginHost[None](
        name='web',
        console=Console(file=io.StringIO(), color_system=None),
        settings={},
        conversation=session,
        settings_database=tmp_path / 'config.db',
    )
    plugin = load_plugin(WebPlugin, host)
    assert len(plugin.capabilities) == 4
    assert isinstance(plugin.plugin, WebPlugin)
    handler = plugin.capabilities[2]
    assert is_capability(handler)
    assert isinstance(handler, ApprovalHandler)

    web_answerer = plugin.plugin.service.answerer

    async def answer_web(choice: str | None = None, custom: str | None = None) -> None:
        await anyio.wait_all_tasks_blocked()
        [question] = web_answerer.questions
        selected = (choice,) if choice is not None else ()
        web_answerer.reply(
            question.id, [AskUserAnswer(header='Approve plan?', selected=selected, custom_answer=custom)]
        )

    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    approved_results: DeferredToolResults | None = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(answer_web, APPROVE)
        approved_results = await handler.handle_deferred_tool_calls(ctx, requests=held_plan)
    assert approved_results is not None
    assert isinstance(approved_results.approvals['p1'], ToolApproved)

    denied_results: DeferredToolResults | None = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(answer_web, None, 'Split step 2')
        denied_results = await handler.handle_deferred_tool_calls(ctx, requests=held_plan)
    assert denied_results is not None
    denied = denied_results.approvals['p1']
    assert isinstance(denied, ToolDenied)
    assert 'Split step 2' in denied.message


async def _fail_call() -> PermissionDecision:  # pragma: no cover
    raise AssertionError('should not be called')


async def test_end_to_end_plan_mode_panel_approval_and_same_run_implementation(tmp_path: Path) -> None:
    """With `planning` plugin off, `/plan on` bundles `Planning`, draws the plan panel, and continues after approval."""
    decisions = iter(
        [
            PlanApprovalDecision(approved=False, feedback='Add unit tests to the plan'),
            PlanApprovalDecision(approved=True),
        ]
    )

    async def approve_plan(request: PlanApprovalRequest) -> PlanApprovalDecision:
        del request
        return next(decisions)

    async def approve_perm(request: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        raise AssertionError(f'unexpected permission request: {request}')

    calls = [
        ToolCallPart('write_file', {'path': 'feature.py', 'content': 'too early'}),
        ToolCallPart(
            'write_plan',
            {
                'items': [
                    {'id': '1', 'content': 'Implement feature', 'status': 'in_progress', 'active_form': 'Implementing'},
                    {'id': '2', 'content': 'Write tests'},
                ]
            },
        ),
        ToolCallPart(EXIT_PLAN_MODE_TOOL_NAME, {'summary': '1. Implement feature'}),
        ToolCallPart(EXIT_PLAN_MODE_TOOL_NAME, {'summary': '1. Implement feature\n2. Write tests'}),
        ToolCallPart('write_file', {'path': 'feature.py', 'content': 'def ok(): return True\n'}),
    ]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('Implemented!')])

    agent = Agent(_streamed(respond), deps_type=type(None), capabilities=[LocalWorkspace(tmp_path), FileSystem()])
    shell, output = _shell(tmp_path, agent)
    # Attach an attended `ApprovalHandler` (like `AskUserPlugin` / `WebPlugin`).
    shell.plugins = (approval_handler(approve_perm, approve_plan=approve_plan),)

    await shell.commands.execute_async('/plan on')
    assert shell.plan_mode.active is True

    ended = await shell.run_turn(TurnStart(text='add feature'))
    assert ended.outcome == 'completed'
    assert shell.plan_mode.active is False
    assert (tmp_path / 'feature.py').read_text() == 'def ok(): return True\n'

    # Plan panel rendered in the transcript, and `plan.db` was created privately (0o600).
    rendered = output.getvalue()
    assert 'Implementing' in rendered
    assert 'Write tests' in rendered
    plan_db = tmp_path / PLAN_DATABASE
    assert plan_db.exists()
    assert stat.S_IMODE(plan_db.stat().st_mode) == 0o600
    saved = await SqlitePlanStore(str(plan_db), session=shell.session.summary.id).get_items()
    assert [item.content for item in saved] == ['Implement feature', 'Write tests']

    # Deleting the conversation clears its saved plan.
    await shell.plan_mode.clear_conversation(shell.session.summary.id)
    assert await SqlitePlanStore(str(plan_db), session=shell.session.summary.id).get_items() == []


async def test_no_duplicate_plan_panel_when_planning_plugin_is_enabled(tmp_path: Path) -> None:
    calls = [ToolCallPart('write_plan', {'items': [{'id': '1', 'content': 'Single panel step'}]})]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('done')])

    shell, output = _shell(
        tmp_path,
        Agent(_streamed(respond)),
        load_plugins=True,
        builtin_plugins=(
            PluginSettings(
                id='planning',
                factory='pydantic_ai_pax.builtin_plugins.planning:PlanningPlugin',
                enabled=True,
            ),
        ),
    )
    await shell.loader.load_all()
    try:
        await shell.commands.execute_async('/plan on')
        ended = await shell.run_turn(TurnStart(text='plan'))
        assert ended.outcome == 'completed'
        assert output.getvalue().count('◻ Single panel step') == 1
    finally:
        await shell.loader.close('exit')


async def test_custom_agent_with_own_planning_keeps_store_and_renders_panel(tmp_path: Path) -> None:
    store = InMemoryPlanStore()
    calls = [ToolCallPart('write_plan', {'items': [{'id': '1', 'content': 'Agent store step'}]})]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(_streamed(respond), deps_type=type(None), capabilities=[Planning(store=store)])
    shell, output = _shell(tmp_path, agent)
    await shell.commands.execute_async('/plan on')

    ended = await shell.run_turn(TurnStart(text='plan'))
    assert ended.outcome == 'completed'
    assert [item.content for item in await store.get_items()] == ['Agent store step']
    assert 'Agent store step' in output.getvalue()


async def test_unsaved_session_plan_mode_uses_memory_store_and_renders_panel(tmp_path: Path) -> None:
    plan_mode = SessionPlanMode[None](conversation_id=lambda: 'conv-1', database=None)
    plan_mode.set_active(True)
    caps = plan_mode.capabilities(has_planning=False, has_panels=False)
    assert len(caps) == 2

    calls = [ToolCallPart('write_plan', {'items': [{'id': '1', 'content': 'In-memory step'}]})]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('done')])

    rendered: list[object] = []

    async def capture(_ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if (panel := plan_mode.render(event)) is not None:
                rendered.append(panel)

    agent = Agent(_streamed(respond), deps_type=type(None), capabilities=list(caps))
    await agent.run('plan', conversation_id='conv-1', event_stream_handler=capture)
    assert len(rendered) == 1

    # Other conversation IDs (e.g. delegated tasks) get isolated in-memory stores without tracking panels.
    calls.append(ToolCallPart('write_plan', {'items': [{'id': '1', 'content': 'Other conv step'}]}))
    await agent.run('plan', conversation_id='other-conv', event_stream_handler=capture)
    assert len(rendered) == 1

    def _plan_return(messages: Sequence[ModelMessage]) -> str:
        returns = [
            str(part.content)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert len(returns) == 1
        return returns[0]

    calls.append(ToolCallPart('read_plan', {}))
    before_clear = await agent.run('read', conversation_id='conv-1')
    before_text = _plan_return(before_clear.all_messages())
    assert 'In-memory step' in before_text
    assert 'Other conv step' not in before_text

    # Clearing the conversation drops its in-memory plan.
    await plan_mode.clear_conversation('conv-1')
    calls.append(ToolCallPart('read_plan', {}))
    after_clear = await agent.run('read', conversation_id='conv-1')
    assert 'In-memory step' not in _plan_return(after_clear.all_messages())


async def test_mid_turn_toggle_drops_permissions_to_read_only(tmp_path: Path) -> None:
    calls = [ToolCallPart('write_file', {'path': 'mid_turn.txt', 'content': 'blocked'})]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(_streamed(respond), deps_type=type(None), capabilities=[LocalWorkspace(tmp_path), FileSystem()])
    shell, _ = _shell(tmp_path, agent)
    assert shell.context.settings.permissions == 'auto'
    shell.session.plugins = shell.run_plugins()
    # Before PlanMode is bound for a turn, toggling `/plan on` mid-turn engages `pending_on`, dropping
    # permissions to `read-only` so writes ask (and are denied cleanly when headless).
    with shell.plan_mode.turn(bound=False):
        notice = shell.plan_mode.set_active(True)
        assert 'ask first for this turn' in notice
        assert shell.plan_mode.pending_on is True
        result = await shell.session.prompt('write')
    returns = [
        part
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert [part.outcome for part in returns] == ['denied']
    assert not (tmp_path / 'mid_turn.txt').exists()
    # Once the turn ends, `pending_on` clears and next turn binds `PlanMode` itself.
    assert shell.plan_mode.pending_on is False


async def test_mid_turn_toggle_with_plan_mode_bound_reaches_the_next_request(tmp_path: Path) -> None:
    """With `PlanMode` bound, `/plan on` mid-turn switches plan mode on before the next model request is prepared."""
    seen_tools: list[set[str]] = []
    calls = [
        ToolCallPart('read_file', {'path': 'notes.txt'}),
        ToolCallPart('write_file', {'path': 'notes.txt', 'content': 'changed'}),
    ]
    (tmp_path / 'notes.txt').write_text('original')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        seen_tools.append({tool.name for tool in info.function_tools})
        if len(seen_tools) == 1:
            # The user switches plan mode on while the model is answering, before its call is dispatched.
            assert 'ask first until full plan mode starts on the next model request' in shell.plan_mode.set_active(True)
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(_streamed(respond), deps_type=type(None), capabilities=[LocalWorkspace(tmp_path), FileSystem()])
    shell, _ = _shell(tmp_path, agent)
    # Plan mode was used earlier in the conversation, so `PlanMode` stays bound with plan mode off.
    shell.plan_mode.set_active(True)
    shell.plan_mode.set_active(False)
    shell.session.plugins = shell.run_plugins()
    with shell.plan_mode.turn(bound=True):
        result = await shell.session.prompt('edit the notes')
    returns = [
        part
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    # The read the model was answering with runs; the next request is in plan mode, which denies the write.
    assert [part.outcome for part in returns] == ['success', 'denied']
    assert EXIT_PLAN_MODE_TOOL_NAME not in seen_tools[0]
    assert EXIT_PLAN_MODE_TOOL_NAME in seen_tools[1]
    assert (tmp_path / 'notes.txt').read_text() == 'original'
    # Switching it off again unloads it before the next request of the next turn.
    shell.plan_mode.set_active(False)
    calls.append(ToolCallPart('write_file', {'path': 'notes.txt', 'content': 'changed'}))
    shell.session.plugins = shell.run_plugins()
    followup = await shell.session.prompt('now edit')
    assert [
        part.outcome
        for msg in followup.new_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ] == ['success']


async def test_headless_denies_unanswered_plan_approval_and_terminal_agent_gets_fallback(tmp_path: Path) -> None:
    calls = [ToolCallPart(EXIT_PLAN_MODE_TOOL_NAME, {'summary': 'My plan'})]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('stopped')])

    # 1. Headless (`console.is_terminal=False`, no plugins): `DenyUnansweredInSession` denies cleanly.
    shell, _ = _shell(tmp_path, Agent(_streamed(respond)))
    await shell.commands.execute_async('/plan on')
    shell.session.plugins = shell.run_plugins()
    result = await shell.session.prompt('plan')
    returns = [
        part
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert returns[0].outcome == 'denied'
    assert returns[0].content == PLAN_UNANSWERED

    # 2. `pax --agent` on a terminal (`load_plugins=False`, `is_terminal=True`) binds terminal plan approval fallback
    # both when `/plan on` is used and when the supplied agent carries its own `PlanMode`.
    tty_console = Console(file=io.StringIO(), force_terminal=True, color_system=None)
    plain_tty_shell, _ = _shell(tmp_path / 'tty_slash', Agent(TestModel()), console=tty_console)
    assert not any(isinstance(cap, HandleDeferredToolCalls) for cap in plain_tty_shell.run_plugins())
    await plain_tty_shell.commands.execute_async('/plan on')
    assert any(isinstance(cap, HandleDeferredToolCalls) for cap in plain_tty_shell.run_plugins())

    own_plan_agent = Agent(TestModel(), deps_type=type(None), capabilities=[PlanMode(planning=False)])
    tty_shell, _ = _shell(tmp_path / 'tty_own', own_plan_agent, console=tty_console)
    assert any(isinstance(cap, HandleDeferredToolCalls) for cap in tty_shell.run_plugins())


async def test_clear_resets_plan_mode(tmp_path: Path) -> None:
    shell, _ = _shell(tmp_path)
    await shell.commands.execute_async('/plan on')
    assert shell.plan_mode.active is True
    assert shell.plan_mode.bound_for_conversation is True

    await shell.commands.execute_async('/clear')
    assert shell.plan_mode.active is False
    assert shell.plan_mode.bound_for_conversation is False
    assert 'plan mode' not in shell.status.text()


async def test_code_mode_mounts_read_only_in_plan_mode_and_keeps_exit_plan_mode_native(tmp_path: Path) -> None:
    secret = tmp_path.resolve() / 'secret.txt'
    secret.write_text('original')
    snippet = (
        'import pathlib\n'
        f'p = pathlib.Path({str(secret)!r})\n'
        'try:\n'
        '    p.write_text("hacked")\n'
        '    result = "wrote"\n'
        'except PermissionError:\n'
        '    result = "blocked"\n'
        'result\n'
    )
    active = True
    seen_tools: list[set[str]] = []

    async def approve_plan(request: PlanApprovalRequest) -> PlanApprovalDecision:
        del request
        return PlanApprovalDecision(approved=True)

    calls = [
        ToolCallPart('run_code', {'code': snippet}),
        ToolCallPart(f'pm_{EXIT_PLAN_MODE_TOOL_NAME}', {'summary': 'plan'}),
        ToolCallPart('write_file', {'path': 'after.txt', 'content': 'ok'}),
        ToolCallPart('run_code', {'code': snippet}),
    ]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        seen_tools.append({tool.name for tool in info.function_tools})
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('done')])

    file_system = FileSystem[None](read_only_patterns=[])
    plan_mode = PrefixTools(
        PlanMode[None](
            active=lambda _ctx: active,
            planning=False,
            on_approve=lambda _ctx: _set_flag(flag_box),
        ),
        prefix='pm',
    )
    flag_box = [True]

    def _set_flag(box: list[bool]) -> None:
        nonlocal active
        box[0] = False
        active = False

    sandbox = speculative_capabilities(SpeculationCounters(), [file_system, plan_mode], speculate=False)

    agent = Agent(
        _streamed(respond),
        deps_type=type(None),
        capabilities=[
            file_system,
            plan_mode,
            HandleDeferredToolCalls(plan_approval_ask(approve_plan)),
            *sandbox,
            LocalWorkspace(tmp_path),
        ],
    )
    result = await agent.run('go')
    returns = [
        part
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert 'blocked' in str(returns[0].content)
    # `exit_plan_mode` stayed native outside `run_code`, and prefixed `PlanMode` stated then withdrew its guidance.
    assert f'pm_{EXIT_PLAN_MODE_TOOL_NAME}' in seen_tools[0]
    requests = [msg for msg in result.all_messages() if isinstance(msg, ModelRequest)]
    deltas = [
        part.content
        for req in requests
        for part in req.parts
        if isinstance(part, InstructionDeltaPart) and str(part.id) == 'capability:plan_mode'
    ]
    assert deltas == [DEFAULT_PLAN_MODE_INSTRUCTIONS, None]
    # Both native `write_file` and `run_code` `pathlib` writes succeed immediately after plan approval in the same run.
    assert (tmp_path / 'after.txt').read_text() == 'ok'
    assert 'wrote' in str(returns[3].content)
    assert secret.read_text() == 'hacked'

    # Re-entering `/plan on` mid-turn when `PlanMode` is bound downgrades a writable sandbox mount at once: for the
    # call the model is answering with through the session's permissions at `read-only`, and from the next model
    # request through plan mode itself.
    secret.write_text('guarded')
    shell, _ = _shell(tmp_path / 'mid_turn_cm', settings=Settings(model=None, code_mode=True))
    shell.plan_mode.set_active(True)
    shell.plan_mode.set_active(False)
    plan_caps = shell.plan_mode.capabilities(has_planning=True, has_panels=True)
    step = 0
    plan_mode_on: list[bool] = []

    def mid_turn_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        nonlocal step
        step += 1
        plan_mode_on.append(EXIT_PLAN_MODE_TOOL_NAME in {tool.name for tool in info.function_tools})
        if step == 1:
            shell.plan_mode.set_active(True)
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': snippet})])
        if step == 2:
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': snippet})])
        return ModelResponse(parts=[TextPart('done')])

    mid_sandbox = speculative_capabilities(SpeculationCounters(), [file_system, *plan_caps], speculate=False)
    mid_agent = Agent(
        _streamed(mid_turn_respond),
        deps_type=type(None),
        capabilities=[file_system, *plan_caps, *shell.permissions, *mid_sandbox, LocalWorkspace(tmp_path)],
    )
    with shell.plan_mode.turn(bound=True):
        mid_result = await mid_agent.run('go')
        assert shell.plan_mode.pending_on is True
    assert shell.plan_mode.pending_on is False
    mid_returns = [
        part
        for msg in mid_result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert ['blocked' in str(part.content) for part in mid_returns] == [True, True]
    assert secret.read_text() == 'guarded'
    # Plan mode itself was off for the first request and on from the second.
    assert plan_mode_on == [False, True, True]


async def test_ask_user_plugin_approval_handler_keeps_two_capabilities(tmp_path: Path) -> None:
    tty = Console(file=io.StringIO(), force_terminal=True, color_system=None)
    host = PluginHost[None](
        name='ask_user',
        console=tty,
        settings={},
        conversation=Session(Agent(TestModel()), deps=None, workspace=tmp_path),
        settings_database=tmp_path / 'config.db',
    )
    plugin = load_plugin(AskUserPlugin, host)
    assert len(plugin.capabilities) == 2
    assert isinstance(plugin.capabilities[1], AbstractCapability)

    # `has_plan_mode_guard` unwraps `WrapperCapability` and ignores dynamic capability callables.
    def _cap_fn(_ctx: RunContext[None]) -> AbstractCapability[None] | None:  # pragma: no cover
        return None

    assert has_plan_mode_guard([_cap_fn, PrefixTools(PlanMode[None](planning=False), prefix='pm')]) is True
    assert has_plan_mode_guard([_cap_fn]) is False
    # A guard on its own counts for nothing: without `PlanMode`, nothing loads it.
    assert has_plan_mode_guard([PrefixTools(PlanModeGuard[None](), prefix='pm')]) is False
    assert has_planning_capability([_cap_fn, PrefixTools(Planning[None](), prefix='p')]) is True
    assert has_planning_capability([_cap_fn]) is False


async def test_lone_plan_mode_guard_does_not_block_slash_plan(tmp_path: Path) -> None:
    """A `PlanModeGuard` bound without `PlanMode` enforces nothing, so `/plan` stays Pax's to switch."""
    calls = [ToolCallPart('write_file', {'path': 'blocked.txt', 'content': 'nope'})]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('done')])

    guard_agent = Agent(
        _streamed(respond),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path), FileSystem(), PlanModeGuard[None](active=False)],
    )
    shell, _ = _shell(tmp_path, guard_agent)

    assert 'Plan mode on' in await shell.commands.execute_async('/plan on')
    assert shell.plan_mode.active is True
    assert has_plan_mode_guard(shell.run_plugins())

    shell.session.plugins = shell.run_plugins()
    result = await shell.session.prompt('try to write')
    returns = [
        part
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    # Pax's own `PlanMode` is bound and denies the write.
    assert [part.outcome for part in returns] == ['denied']
    assert not (tmp_path / 'blocked.txt').exists()


async def test_external_agent_plan_mode_cannot_be_overridden_by_slash_plan(tmp_path: Path) -> None:
    calls = [ToolCallPart('write_file', {'path': 'blocked.txt', 'content': 'nope'})]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        if calls:
            return ModelResponse(parts=[calls.pop(0)])
        return ModelResponse(parts=[TextPart('done')])

    own_plan_agent = Agent(
        _streamed(respond),
        deps_type=type(None),
        capabilities=[LocalWorkspace(tmp_path), FileSystem(), PlanMode(planning=False)],
    )
    shell, _ = _shell(tmp_path, own_plan_agent)

    assert await shell.commands.execute_async('/plan status') == EXTERNALLY_MANAGED
    assert await shell.commands.execute_async('/plan on') == EXTERNALLY_MANAGED
    assert await shell.commands.execute_async('/plan off') == EXTERNALLY_MANAGED
    assert shell.plan_mode.toggle() == EXTERNALLY_MANAGED
    assert shell.plan_mode.active is False
    assert shell.plan_mode.bound_for_conversation is False
    assert not has_plan_mode_guard(shell.run_plugins())

    # Even if a caller queries `capabilities(has_plan_mode=True)` directly, Pax never binds a shadowing `PlanMode`.
    assert shell.plan_mode.capabilities(has_plan_mode=True, has_planning=False, has_panels=False) == ()

    shell.session.plugins = shell.run_plugins()
    result = await shell.session.prompt('try to write')
    returns = [
        part
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert [part.outcome for part in returns] == ['denied']
    assert not (tmp_path / 'blocked.txt').exists()

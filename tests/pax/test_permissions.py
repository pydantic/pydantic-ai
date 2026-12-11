"""`/permissions`: the `run.permissions` mode on every run, its approval question, the denial of last resort, and the
settings that always ask outside `full`."""

import io
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import get_args

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, RunContext, Tool, ToolDenied
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    Capability,
    DynamicCapability,
    HandleDeferredToolCalls,
    LocalWorkspace,
)
from pydantic_ai.exceptions import CallDeferred, SkipToolExecution
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer
from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserResponse
from pydantic_ai_harness.deny_unanswered import DEFAULT_MESSAGE, DenyUnanswered
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.permissions import (
    Approver,
    PermissionDecision,
    PermissionMode as HarnessPermissionMode,
    PermissionRequest,
)
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.sub_agents import SubAgents
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.builtin_plugins.ask_user_menu import QuestionMenu, TerminalAnswerer, terminal_approver
from pydantic_ai_pax.builtin_plugins.browser import install_chromium_command
from pydantic_ai_pax.builtin_plugins.web import WebPlugin
from pydantic_ai_pax.builtin_plugins.web.live import BrowserAnswerer
from pydantic_ai_pax.builtin_plugins.web.protocol import QuestionAsked, QuestionClosed
from pydantic_ai_pax.cli.headless import run_headless
from pydantic_ai_pax.config import DEFAULT_RULE_FILES, PERMISSIONS_SETTING, PermissionMode, Settings
from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, bare_screen
from pydantic_ai_pax.plugins.process_plugins import LiveRuntime, handling
from pydantic_ai_pax.runtime.capability_guard import PluginGuard
from pydantic_ai_pax.runtime.permissions import (
    APPROVE,
    APPROVE_SESSION,
    DENY,
    HEADER,
    PLAN_APPROVAL_WAIT,
    PROTECTED,
    RULE_FILE_HEADER,
    RULE_FILE_REASON,
    RULE_FILE_UNANSWERED,
    TOOL_APPROVAL_WAIT,
    UNANSWERED,
    approval_handler,
    approval_question,
    approval_reason,
    ask_call_approvals,
    call_approval_question,
    decision,
    is_capability,
    proposed_diff,
    protected_paths,
    require_tool_approval,
    session_permissions,
    wait_for_approval,
    without_interactive_handlers,
)
from pydantic_ai_pax.runtime.process import ClaiProcess
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.speculation import SpeculationCounters
from pydantic_ai_pax.runtime.speculative_mode import speculative_capabilities
from tests.pax.function_models import streamed

COMMAND = 'rm -rf doomed'


def request(action: str = 'command', subject: str = COMMAND, **args: object) -> PermissionRequest:
    name = 'run_command' if action == 'command' else 'edit_file'
    call = ToolCallPart(name, args or {'command': subject}, tool_call_id='call1')
    return PermissionRequest(
        call=call, action='command' if action == 'command' else 'write', subject=subject, reason='Asks.'
    )


def removing_agent(folder: Path, ran: list[str]) -> Agent[None, str]:
    """An agent that runs `COMMAND` once with a shell tool declared as harness `Shell` declares its own."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])
        return ModelResponse(parts=[ToolCallPart('run_command', {'command': COMMAND})])

    def run_command(command: str) -> str:
        ran.append(command)
        return f'ran {command}'

    tool = Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})
    return Agent(streamed(respond), deps_type=type(None), tools=[tool])


def recording_approver(asked: list[PermissionRequest]) -> Approver:
    """An approver that approves every call `Permissions` holds, recording each request in `asked`."""

    async def approve(held: PermissionRequest) -> PermissionDecision:
        asked.append(held)
        return PermissionDecision(approved=True)

    return approve


def runtime(
    tmp_path: Path,
    agent: Agent[None, str],
    plugins: Sequence[AgentCapability[None]] = (),
    settings: Settings | None = None,
) -> tuple[SessionRuntime[None, str], io.StringIO]:
    output = io.StringIO()
    shell = create_shell(
        agent,
        deps=None,
        plugins=plugins,
        usage_limits=None,
        console=Console(file=output, force_terminal=False, width=200),
        settings=settings or Settings(model=None, code_mode=False),
        store=None,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=tmp_path,
        process=ClaiProcess.open(SettingsStore(tmp_path / 'config.db')),
        signals=False,
    )
    return shell, output


@pytest.mark.parametrize(('mode', 'runs'), [('full', True), ('auto', False)])
async def test_a_session_no_one_can_be_asked_in_denies_held_calls(tmp_path: Path, mode: str, runs: bool) -> None:
    """Without a terminal or browser to ask, `auto` denies the `rm -rf` and says how to let it run; `full` runs it."""
    ran: list[str] = []
    shell, output = runtime(tmp_path, removing_agent(tmp_path, ran))
    shell.send_input(f'/permissions {mode}')
    shell.send_input('clean up')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    assert ran == ([COMMAND] if runs else [])
    if not runs:
        assert f'Tool said: {UNANSWERED}' in output.getvalue()


@pytest.mark.parametrize(
    ('attended', 'guarded'),
    [
        pytest.param(False, False, id='unattended'),
        pytest.param(True, False, id='attended'),
        pytest.param(True, True, id='attended-through-plugin-guard'),
    ],
)
async def test_only_a_session_no_one_can_be_asked_in_denies_other_approvals(
    tmp_path: Path, attended: bool, guarded: bool
) -> None:
    """A call needing approval that `Permissions` didn't hold is denied only when nobody can be asked.

    With an approval handler bound, someone is there, so `DenyUnanswered` is not bound and the call isn't denied.
    That holds for a handler inside the `PluginGuard` a settings-built plugin capability gets too.
    """
    ran: list[str] = []
    asked: list[PermissionRequest] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])
        return ModelResponse(parts=[ToolCallPart('publish', {})])

    publish = Tool(lambda: ran.append('publish') or 'published', name='publish', requires_approval=True)
    agent = Agent(streamed(respond), deps_type=type(None), tools=[publish])
    handler: AgentCapability[None] = approval_handler(recording_approver(asked))
    if guarded:
        handler = PluginGuard[None](handler, plugin='approvals')
    shell, output = runtime(tmp_path, agent, plugins=(handler,) if attended else ())
    shell.send_input('publish it')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    assert ran == [] and asked == []
    assert (f'Tool said: {DEFAULT_MESSAGE}' in output.getvalue()) is not attended
    denied = any(isinstance(capability, DenyUnanswered) for capability in shell.run_plugins())
    assert denied is not attended


async def test_permissions_command_shows_and_sets_the_mode(tmp_path: Path) -> None:
    shell, output = runtime(tmp_path, removing_agent(tmp_path, []))
    assert 'auto mode' in shell.status.text()
    shell.send_input('/permissions')
    shell.send_input('/permissions read-only')
    shell.send_input('/permissions sometimes')
    shell.send_input('/exit')
    await shell.run()
    text = output.getvalue()
    auto = (
        'Permissions: Auto: file edits and commands run; commands that delete, push, install, or reach the network ask '
        "first, changes to Pax's own settings and rule files always ask, and run_code gets the workspace read-only."
    )
    assert auto in ' '.join(text.split())
    assert '/permissions auto' in text
    assert 'Permissions: Read only: every file write and command asks first.' in text
    assert 'Usage: /permissions [full|auto|read-only]' in text
    assert shell.context.settings.permissions == 'read-only'
    assert 'read-only' in shell.status.text()
    assert shell.commands.get('permissions').complete([]) == ('full', 'auto', 'read-only')  # pyright: ignore[reportOptionalMemberAccess]


def test_default_permission_mode_is_auto_and_explicit_saved_mode_is_preserved(tmp_path: Path) -> None:
    """New sessions start in `auto`, while an explicitly saved `run.permissions` override is kept."""
    assert Settings().permissions == 'auto'
    store = SettingsStore(tmp_path / 'config.db')
    assert store.load().permissions == 'auto'
    for saved in ('full', 'auto', 'read-only'):
        store.set(PERMISSIONS_SETTING, saved)
        assert SettingsStore(tmp_path / 'config.db').load().permissions == saved


async def test_headless_denies_held_command_under_default_auto_without_hanging(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`pax -p` with default settings starts in `auto` and denies held commands immediately instead of hanging."""
    ran: list[str] = []
    store = SettingsStore(tmp_path / 'config.db')
    code = await run_headless(
        text='clean up',
        settings=Settings(model=None, code_mode=False),
        store=store,
        project=ProjectSettings(),
        agent=removing_agent(tmp_path, ran),
    )
    assert code == 0
    assert ran == []
    assert f'Tool said: {UNANSWERED}' in capsys.readouterr().out


def test_approval_question_offers_the_three_choices() -> None:
    question = approval_question(request(subject='echo\ta \x1b[31mred\x1b[0m\u2028\u2029x\u00a0y'))
    [asked] = question.questions
    assert question.id == 'call1'
    assert asked.header == HEADER
    assert [option.label for option in asked.options] == [APPROVE, APPROVE_SESSION, DENY]
    assert asked.question == 'Asks. Run this command?\necho    a [31mred[0mx\u00a0y'
    assert 'this file' in approval_question(request('write', 'a.py')).questions[0].options[1].description  # pyright: ignore[reportOperatorIssue]
    assert approval_question(request('write', 'a.py')).questions[0].question == 'Asks. Write a.py?'
    long = approval_question(request(subject='x' * 600)).questions[0].question
    assert len(long) == 500 and long.endswith('…')


def test_call_approval_question_offers_approve_or_deny() -> None:
    """A call `Permissions` does not hold has no subject to remember, so the question offers no session choice."""
    question = call_approval_question(ToolCallPart('delete', {'path': 'a\tb.txt'}, tool_call_id='call1'))
    [asked] = question.questions
    assert (question.id, asked.header, asked.question) == ('call1', HEADER, 'Run delete({"path":"a\\tb.txt"})?')
    assert [option.label for option in asked.options] == [APPROVE, DENY]
    long = call_approval_question(ToolCallPart('delete', {'path': 'x' * 600})).questions[0].question
    assert len(long) == 500 and long.endswith('…?')


@pytest.mark.parametrize(
    ('response', 'expected'),
    [
        (AskUserResponse(cancelled=True), PermissionDecision(approved=False)),
        (AskUserResponse(), PermissionDecision(approved=False)),
        (
            AskUserResponse(answers=(AskUserAnswer(header=HEADER, selected=(APPROVE,)),)),
            PermissionDecision(approved=True),
        ),
        (
            AskUserResponse(answers=(AskUserAnswer(header=HEADER, selected=(APPROVE_SESSION,)),)),
            PermissionDecision(approved=True, remember=True),
        ),
        (
            AskUserResponse(answers=(AskUserAnswer(header=HEADER, selected=(DENY,)),)),
            PermissionDecision(approved=False),
        ),
        (
            AskUserResponse(answers=(AskUserAnswer(header=HEADER, custom_answer='not now'),)),
            PermissionDecision(approved=False, reason='not now'),
        ),
    ],
)
def test_decision(response: AskUserResponse, expected: PermissionDecision) -> None:
    assert decision(response) == expected


def test_proposed_diff() -> None:
    assert proposed_diff(request()) is None
    assert proposed_diff(request('write', 'a.py', path='a.py')) is None
    assert proposed_diff(request('write', 'a.py', path='a.py', content=3)) is None
    assert (
        proposed_diff(request('write', 'a.py', path='a.py', content='one\n'))
        == '--- a/a.py\n+++ b/a.py\n@@ -0,0 +1 @@\n+one\n'
    )
    edited = proposed_diff(
        request(
            'write',
            'a.py',
            path='a.py',
            old_text='a\n',
            new_text='b\n',
            replacements=[{'old_text': 'c\n', 'new_text': 'd\n'}],
        )
    )
    assert edited is not None and '-a\n+b\n' in edited and '-c\n+d\n' in edited


@pytest.mark.parametrize(
    ('held', 'printed'),
    [
        pytest.param(request(subject='ls'), 'ls', id='command'),
        pytest.param(
            request(subject='echo ready\n' + '# padding\n' * 12 + 'rm -rf valuable'),
            'rm -rf valuable',
            id='multi-line-command',
        ),
        pytest.param(request(subject='echo ' + 'x' * 600 + ' && rm -rf doomed'), 'rm -rf doomed', id='long-command'),
        pytest.param(request('write', 'a.py', path='a.py', content='x'), None, id='path'),
        pytest.param(request('write', 'd/' * 300 + 'a.py', path='a.py', content='x'), 'd/d/a.py', id='long-path'),
    ],
)
async def test_terminal_approver_prints_what_the_picker_may_cut(held: PermissionRequest, printed: str | None) -> None:
    """The picker cuts its question to the rows the terminal leaves it, so a command is always printed in full first."""
    output = io.StringIO()
    frames: list[tuple[str, ...]] = []

    def pick(menu: QuestionMenu) -> tuple[str, ...]:
        frames.append(menu.frame(width=80, height=24))
        return (APPROVE_SESSION,)

    answerer = TerminalAnswerer(full_screen=bare_screen, console=Console(file=output, width=1000), runner=pick)
    assert await terminal_approver(answerer)(held) == PermissionDecision(approved=True, remember=True)
    if printed is None:
        assert output.getvalue() == ''
    else:
        assert printed in output.getvalue()
    if held.subject.startswith('echo ready'):
        # Why it must be printed: a 24-row terminal's picker shows the first rows only.
        assert not any('rm -rf valuable' in row for row in frames[0])


async def test_the_browser_shows_an_approval_card() -> None:
    published: list[QuestionAsked | QuestionClosed] = []
    answerer = BrowserAnswerer(publish=lambda message, _: published.append(message), terminal=None)
    decisions: list[PermissionDecision] = []
    held = request('write', 'a.py', path='a.py', content='one\n')
    async with anyio.create_task_group() as group:

        async def approve() -> None:
            decisions.append(await answerer.approve(held))

        group.start_soon(approve)
        await anyio.wait_all_tasks_blocked()
        [questions] = answerer.questions
        assert questions.approval is not None
        assert (questions.approval.tool, questions.approval.action, questions.approval.subject) == (
            'edit_file',
            'write',
            'a.py',
        )
        assert questions.approval.diff is not None and '+one' in questions.approval.diff.diff
        answerer.reply(questions.id, [AskUserAnswer(header=HEADER, custom_answer='no')])
    assert decisions == [PermissionDecision(approved=False, reason='no')]
    assert isinstance(published[0], QuestionAsked)
    assert published[0].questions.approval is not None


async def test_a_command_card_has_no_diff() -> None:
    answerer = BrowserAnswerer(publish=lambda message, _: None, terminal=None)
    async with anyio.create_task_group() as group:
        group.start_soon(answerer.approve, request())
        await anyio.wait_all_tasks_blocked()
        [questions] = answerer.questions
        assert questions.approval is not None and questions.approval.diff is None
        answerer.reply(questions.id, None)


@pytest.mark.parametrize(
    ('saved', 'shown'), [({'run.permissions': 'auto'}, 'auto'), ({'run.permissions': 3}, None), ({}, None)]
)
def test_the_status_names_the_mode(saved: dict[str, object], shown: str | None) -> None:
    def setting(key: str) -> object:
        if key not in saved:
            raise KeyError(key)
        return saved[key]

    host = PluginHost[None](name='web', console=Console(file=io.StringIO()), settings={}, setting=setting)  # pyright: ignore[reportArgumentType]
    assert WebPlugin.from_host(host).service.default().status().permissions == shown


async def test_approval_handler_answers_held_calls_and_backstop_denies_the_rest(tmp_path: Path) -> None:
    ran: list[str] = []
    asked: list[PermissionRequest] = []
    approve = recording_approver(asked)

    agent = removing_agent(tmp_path, ran)
    result = await agent.run('go', capabilities=[*session_permissions(lambda: 'auto'), approval_handler(approve)])
    assert ran == [COMMAND] and [held.subject for held in asked] == [COMMAND]
    assert result.output == f'Tool said: ran {COMMAND}'

    other = DeferredToolRequests(approvals=[ToolCallPart('other', {}, tool_call_id='x')])
    [_, unanswered, _] = session_permissions(lambda: 'auto')
    results = await unanswered.handle_deferred_tool_calls(None, requests=other)  # pyright: ignore[reportArgumentType]
    assert results is not None and list(results.approvals) == ['x']
    denial = results.approvals['x']
    assert isinstance(denial, ToolDenied) and denial.message == DEFAULT_MESSAGE
    assert await unanswered.handle_deferred_tool_calls(None, requests=DeferredToolRequests()) is None  # pyright: ignore[reportArgumentType]


def test_auto_holds_the_chromium_installer() -> None:
    """Reads configured command patterns and a command string, not a model request, so no VCR."""
    [permissions, _, _] = session_permissions(lambda: 'auto')
    assert any(re.search(pattern, install_chromium_command()) for pattern in permissions.ask_commands)


async def test_code_mode_holds_a_shell_call_from_run_code(tmp_path: Path) -> None:
    """Code mode folds `shell` into `run_code` with `FOLD_INTO_CODE_MODE`, keeping `code_arg_name`, so its commands are held."""
    (tmp_path / 'doomed').mkdir()
    asked: list[PermissionRequest] = []

    async def deny(held: PermissionRequest) -> PermissionDecision:
        asked.append(held)
        return PermissionDecision(approved=False)

    calls = iter([ToolCallPart('run_code', {'code': "await shell(command='rm -rf doomed')"})])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[next(calls, TextPart('done'))])

    granted = (Shell[object](tools=['shell'], denied_commands=[]), *session_permissions(lambda: 'auto'))
    sandbox = speculative_capabilities(SpeculationCounters(), granted)
    capabilities = [LocalWorkspace(tmp_path), *granted, approval_handler(deny), *sandbox]
    await Agent(streamed(respond), capabilities=capabilities).run('go')
    assert [held.subject for held in asked] == ['rm -rf doomed']
    assert (tmp_path / 'doomed').is_dir()


async def test_the_terminal_can_answer_the_browsers_approval_first() -> None:
    async def terminal(held: PermissionRequest) -> AskUserResponse:
        return AskUserResponse(answers=(AskUserAnswer(header=HEADER, selected=(APPROVE,)),))

    answerer = BrowserAnswerer(publish=lambda message, _: None, terminal=None, terminal_approval=terminal)
    assert await answerer.approve(request()) == PermissionDecision(approved=True)
    assert answerer.questions == []


@pytest.mark.parametrize(('mode', 'refused'), [('full', False), ('auto', True)])
async def test_a_supplied_agents_self_delegation_is_refused_outside_full(
    tmp_path: Path, mode: str, refused: bool
) -> None:
    """A supplied agent gets `/permissions` per run, which its delegate to `self` would not carry."""
    ran: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])
        if 'delegate_task' in [tool.name for tool in info.function_tools]:
            return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 'clean up'})])
        return ModelResponse(parts=[ToolCallPart('run_command', {'command': COMMAND})])

    def run_command(command: str) -> str:
        ran.append(command)
        return f'ran {command}'

    tool = Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})
    agent = Agent(
        streamed(respond),
        deps_type=type(None),
        tools=[tool],
        capabilities=[SubAgents[None](include_self=True, max_depth=2, agent_folders=None)],
    )
    shell, output = runtime(tmp_path, agent)
    shell.send_input(f'/permissions {mode}')
    shell.send_input('clean up')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    assert ran == ([] if refused else [COMMAND])
    assert ('Delegation is off while /permissions is auto' in output.getvalue()) is refused


@pytest.mark.parametrize(
    ('shared', 'agent_name', 'carried'), [(True, 'helper', True), (False, 'self', True), (False, 'helper', False)]
)
async def test_delegates_that_carry_the_sessions_permissions_are_not_refused(
    shared: bool, agent_name: str, carried: bool
) -> None:
    """Shared with the delegates, or bound to an agent delegating to `self`, `Permissions` reaches the delegate."""
    permissions, _, keep = session_permissions(lambda: 'read-only')
    sub_agents = SubAgents[None](
        include_self=True, agent_folders=None, shared_capabilities=[permissions] if shared else []
    )
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[sub_agents, *([] if shared else [permissions])])
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        agent=agent,
        capabilities={'subagents': sub_agents},
    )
    tool_def = ToolDefinition(name=sub_agents.tool_name, capability_id='subagents')
    args = {'agent_name': agent_name, 'task': 'clean up'}
    if carried:
        assert (
            await keep.before_tool_execute(ctx, call=ToolCallPart('delegate_task', args), tool_def=tool_def, args=args)
            == args
        )
    else:
        with pytest.raises(SkipToolExecution):
            await keep.before_tool_execute(ctx, call=ToolCallPart('delegate_task', args), tool_def=tool_def, args=args)


def test_settings_copy_the_harness_permission_mode() -> None:
    """Pax spells `PermissionMode` out so reading settings imports no harness code; the copy must match."""
    assert get_args(PermissionMode) == get_args(HarnessPermissionMode)


@pytest.fixture
def config_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The user's Pax folder, inside the workspace so the file tools can reach it."""
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'xdg'))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    return tmp_path / 'xdg' / 'pydantic-ai-pax'


def calling(*calls: tuple[str, Mapping[str, object]]) -> FunctionModel:
    """A model that makes `calls` one per step, then repeats the last tool result it got."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(message, ModelResponse) for message in messages)
        if step < len(calls):
            name, args = calls[step]
            return ModelResponse(parts=[ToolCallPart(name, dict(args), tool_call_id=f'call{step}')])
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}' if returned else 'done')])

    return streamed(respond)


class Person:
    """Denies every call, or with `approve` approves it for the session, keeping what it was asked."""

    def __init__(self, *, approve: bool = False) -> None:
        self.approve = approve
        self.asked: list[PermissionRequest] = []

    async def __call__(self, request: PermissionRequest) -> PermissionDecision:
        self.asked.append(request)
        return PermissionDecision(approved=self.approve, remember=self.approve)


RAN: list[str] = []


def run_command(command: str) -> str:
    """A shell tool declared as harness `Shell` declares its own, that records the command instead of running it."""
    RAN.append(command)
    return f'ran {command}'


async def run(
    workspace: Path,
    *calls: tuple[str, Mapping[str, object]],
    mode: PermissionMode = 'auto',
    store: SettingsStore | None = None,
    extra: Sequence[AbstractCapability[None]] = (),
    person: Person | None = None,
    rule_files: Sequence[str] = DEFAULT_RULE_FILES,
) -> Person:
    RAN.clear()
    person = person or Person()
    capabilities = [
        LocalWorkspace(workspace),
        FileSystem[None](),
        *session_permissions(lambda: mode, store=store, rule_files=rule_files),
        *extra,
        approval_handler(person),
    ]
    shell = Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})
    await Agent(calling(*calls), deps_type=type(None), tools=[shell], capabilities=capabilities).run('go')
    return person


def write(path: str) -> tuple[str, Mapping[str, object]]:
    return ('write_file', {'path': path, 'content': '{}'})


@pytest.mark.parametrize(
    'path',
    [
        pytest.param('xdg/pydantic-ai-pax/config.db', id='settings-database'),
        pytest.param('xdg/pydantic-ai-pax/credentials-default.json', id='credentials'),
        pytest.param('xdg/pydantic-ai-pax/plugins/mine.py', id='plugins-folder'),
        pytest.param('xdg/pydantic-clai2/config.db', id='legacy-config-folder'),
        pytest.param('xdg/pydantic-clai2/plugins/mine.py', id='legacy-plugins-folder'),
        pytest.param('.PAX/settings.json', id='other-case'),
        pytest.param('.pax/settings.json', id='project-folder'),
        pytest.param('sub/.clai/settings.json', id='legacy-project-folder'),
        pytest.param('.git/hooks/pre-commit', id='git-hooks'),
        pytest.param('.git/config', id='git-config'),
        pytest.param('.git/config.worktree', id='git-worktree-config'),
        pytest.param('.git/worktrees/wt/config.worktree', id='linked-git-worktree-config'),
        pytest.param('home/.gitconfig', id='user-git-config'),
        pytest.param('xdg/git/config', id='xdg-git-config'),
        pytest.param('db/config.db-wal', id='database-elsewhere'),
        pytest.param('db/plugins/mine.py', id='plugins-next-to-database-elsewhere'),
    ],
)
async def test_auto_asks_before_a_write_to_paxs_settings(tmp_path: Path, config_home: Path, path: str) -> None:
    # The current folder too, as when an older Pax still uses the old one, so it isn't moved and stays protected.
    config_home.mkdir(parents=True)
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    person = await run(tmp_path, write(path), store=SettingsStore(tmp_path / 'db' / 'config.db'))
    [asked] = person.asked
    assert asked.person_only and asked.subject == path
    assert approval_question(asked).questions[0].question == f'{PROTECTED} Write {path}?'
    assert not (tmp_path / path).exists()


async def test_a_reviewer_that_says_safe_still_asks(tmp_path: Path, config_home: Path) -> None:
    # Would approve, but the protected write is held for a person before the reviewer sees it.
    def safe(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'no'})])

    (tmp_path / '.pax').mkdir()
    reviewer = ApprovalReviewer[None](FunctionModel(safe), question='Could this call do harm?')
    person = await run(tmp_path, write('.pax/settings.json'), extra=[reviewer])
    assert [asked.subject for asked in person.asked] == ['.pax/settings.json']
    assert not (tmp_path / '.pax' / 'settings.json').exists()


@pytest.mark.parametrize(
    'command',
    [
        'pax config set model openai:gpt-5.5',
        'pax --login vllm',
        'pax --login=vllm',
        'pax config set run.permissions auto',
        'python -m pydantic_ai_pax config set run.permissions full',
        'uv run pax plugins enable hooks',
        'pydantic-ai-pax config reset model',
        'uvx pydantic-clai2 plugins add x',
        'git config core.hooksPath /tmp/hooks',
        'git -c alias.cfg=config cfg core.hooksPath hooks',
        "git -c 'alias.cfg=!git config core.hooksPath hooks' cfg",
        'git --config-env=alias.cfg=CMD cfg core.hooksPath hooks',
        'GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=alias.cfg GIT_CONFIG_VALUE_0=config git cfg core.hooksPath hooks',
        'git init --template=./template',
        'git init --template ./template',
        'git remote set-url --push origin https://example.com/x.git',
        'git apply --unsafe-paths changes.patch',
        'git remote add mirror https://example.com/x.git',
        'echo x > .pax/settings.json',
        'echo x > "my dir/.pax/settings.json"',
    ],
)
async def test_auto_asks_before_a_command_that_changes_paxs_settings(
    tmp_path: Path, config_home: Path, command: str
) -> None:
    (tmp_path / '.pax').mkdir()
    person = await run(tmp_path, ('run_command', {'command': command}))
    [asked] = person.asked
    assert asked.person_only and asked.subject == command
    assert approval_question(asked).questions[0].question == f'{PROTECTED} Run this command?\n{command}'
    assert RAN == []


def test_both_config_folder_names_are_protected_when_the_old_one_is_a_link(tmp_path: Path, config_home: Path) -> None:
    """Pax uses a linked old folder, but would move to a new one the agent creates on the next start."""
    config_home.parent.mkdir()
    (config_home.parent / 'pydantic-clai2').symlink_to(tmp_path, target_is_directory=True)
    linked = {str(config_home), str(config_home.parent / 'pydantic-clai2'), str(tmp_path.resolve())}
    assert linked <= set(protected_paths())


async def test_reads_and_other_writes_run(tmp_path: Path, config_home: Path) -> None:
    (tmp_path / '.pax').mkdir()
    (tmp_path / '.pax' / 'settings.json').write_text('{}')
    person = await run(
        tmp_path,
        ('read_file', {'path': '.pax/settings.json'}),
        ('run_command', {'command': 'cat .pax/settings.json'}),
        ('run_command', {'command': 'pax config show'}),
        ('run_command', {'command': 'cp notes.md ~'}),
        write('notes.md'),
    )
    assert person.asked == []
    assert RAN == ['cat .pax/settings.json', 'pax config show', 'cp notes.md ~']
    assert (tmp_path / 'notes.md').read_text() == '{}'


async def test_full_lets_a_change_to_paxs_settings_run(tmp_path: Path, config_home: Path) -> None:
    """`/permissions full` is the user's choice to let everything run, Pax's own settings included."""
    (tmp_path / '.pax').mkdir()
    person = await run(tmp_path, write('.pax/settings.json'), mode='full')
    assert person.asked == []
    assert (tmp_path / '.pax' / 'settings.json').read_text() == '{}'


async def test_a_session_no_one_can_be_asked_in_denies_a_change_to_paxs_settings(
    tmp_path: Path, config_home: Path
) -> None:
    """Headless, the write to the plugins folder beside the session's settings database is denied."""
    (tmp_path / 'plugins').mkdir()
    agent = Agent(calling(write('plugins/mine.py')), deps_type=type(None), capabilities=[FileSystem[None]()])
    shell, output = runtime(tmp_path, agent)
    shell.send_input('/permissions auto')
    shell.send_input('add a plugin')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    assert f'Tool said: {UNANSWERED}' in output.getvalue()
    assert not (tmp_path / 'plugins' / 'mine.py').exists()


@pytest.mark.parametrize(('path', 'choices'), [('.pax/settings.json', [APPROVE, DENY]), ('notes.md', None)])
async def test_a_change_to_paxs_settings_offers_no_approval_for_the_session(
    tmp_path: Path, config_home: Path, path: str, choices: list[str] | None
) -> None:
    """In the terminal question and the web card alike, so a session approval never covers a later change."""
    (tmp_path / '.pax').mkdir()
    [held] = (await run(tmp_path, write(path), mode='read-only')).asked
    choices = choices or [APPROVE, APPROVE_SESSION, DENY]
    assert [option.label for option in approval_question(held).questions[0].options] == choices
    answerer = BrowserAnswerer(publish=lambda message, _: None, terminal=None)
    async with anyio.create_task_group() as group:
        group.start_soon(answerer.approve, held)
        await anyio.wait_all_tasks_blocked()
        [questions] = answerer.questions
        assert [option.label for option in questions.questions[0].options] == choices
        assert questions.approval is not None
        assert (questions.approval.reason == PROTECTED) is held.person_only
        answerer.reply(questions.id, None)


@pytest.mark.parametrize(
    ('path', 'kind'),
    [
        pytest.param('AGENTS.md', 'instructs every future session in this project', id='agents'),
        pytest.param('sub/CLAUDE.md', 'instructs every future session in this project', id='nested-claude'),
        pytest.param('agents.md', 'instructs every future session in this project', id='other-case'),
        pytest.param('.agents/skills/x/SKILL.md', 'is a skill the agent can load', id='skill'),
        pytest.param('.claude/skills/x/run.py', 'is a skill the agent can load', id='skill-script'),
        pytest.param('.claude/agents/reviewer.md', 'defines a sub-agent the agent can delegate to', id='sub-agent'),
        pytest.param('.codex/agents/reviewer.toml', 'defines a sub-agent the agent can delegate to', id='codex-agent'),
    ],
)
async def test_auto_asks_once_before_a_write_to_a_rule_file(
    tmp_path: Path, config_home: Path, path: str, kind: str
) -> None:
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    [asked] = (await run(tmp_path, write(path))).asked
    [question] = approval_question(asked).questions
    assert question.header == RULE_FILE_HEADER
    assert question.question.startswith(f'The agent wants to change `{path}`, which {kind}. Approve only if')
    assert '+{}' in question.question
    assert [option.label for option in question.options] == [APPROVE, DENY]
    assert approval_reason(asked) == RULE_FILE_REASON
    assert not (tmp_path / path).exists()


async def test_a_rule_file_question_diffs_against_the_current_file(tmp_path: Path, config_home: Path) -> None:
    (tmp_path / 'AGENTS.md').write_text('keep\nold\n')
    person = await run(
        tmp_path,
        ('write_file', {'path': 'AGENTS.md', 'content': 'keep\nnew\n'}),
        ('edit_file', {'path': 'AGENTS.md', 'old_text': 'old', 'new_text': 'newer'}),
    )
    whole, edit = person.asked
    assert proposed_diff(whole) == '--- a/AGENTS.md\n+++ b/AGENTS.md\n@@ -1,2 +1,2 @@\n keep\n-old\n+new\n'
    assert proposed_diff(edit) == '--- a/AGENTS.md\n+++ b/AGENTS.md\n@@ -1 +1 @@\n-old\n+newer\n'
    output = io.StringIO()
    answerer = TerminalAnswerer(
        full_screen=bare_screen, console=Console(file=output, width=1000), runner=lambda menu: (DENY,)
    )
    await terminal_approver(answerer)(whole)
    assert ' keep\n-old\n+new' in output.getvalue()
    assert (tmp_path / 'AGENTS.md').read_text() == 'keep\nold\n'


async def test_a_rule_file_question_shows_the_path_when_the_file_is_large_or_unreadable(
    tmp_path: Path, config_home: Path
) -> None:
    (tmp_path / 'AGENTS.md').write_text('x' * 100_001)
    (tmp_path / 'CLAUDE.md').write_bytes(b'\xff')
    large, unreadable = (await run(tmp_path, write('AGENTS.md'), write('CLAUDE.md'))).asked
    for asked, path in ((large, 'AGENTS.md'), (unreadable, 'CLAUDE.md')):
        assert asked.subject == path
        assert proposed_diff(asked) is None
        assert approval_question(asked).questions[0].question.endswith(f'\n```\n{path}\n```')


async def test_a_write_through_a_link_to_a_rule_file_asks_as_one(tmp_path: Path, config_home: Path) -> None:
    (tmp_path / 'AGENTS.md').write_text('old\n')
    (tmp_path / 'notes.md').symlink_to(tmp_path / 'AGENTS.md')
    [asked] = (await run(tmp_path, write('notes.md'))).asked
    assert approval_question(asked).questions[0].header == RULE_FILE_HEADER
    assert '-old' in (proposed_diff(asked) or '')


@pytest.mark.parametrize(
    ('command', 'paths'),
    [
        ('echo x > AGENTS.md', '`AGENTS.md`'),
        ('echo x >>sub/CLAUDE.md', '`sub/CLAUDE.md`'),
        ('echo x | tee -a CLAUDE.md', '`CLAUDE.md`'),
        ("sed -i 's/a/b/' AGENTS.md", '`AGENTS.md`'),
        ('perl -pi -e s/a/b/ AGENTS.md', '`AGENTS.md`'),
        ('truncate -s 0 AGENTS.md', '`AGENTS.md`'),
        ('rm .agents/skills/x/SKILL.md', '`.agents/skills/x/SKILL.md`'),
        ('mv notes.md AGENTS.md', '`AGENTS.md`'),
        ('mv AGENTS.md backup.md', '`AGENTS.md`'),
        ('cp AGENTS.md sub/', '`AGENTS.md`'),
        ('cp notes.md AGENTS.md .claude/agents/reviewer.md', '`AGENTS.md`, `.claude/agents/reviewer.md`'),
        ('echo "x > AGENTS.md', '`AGENTS.md`'),
        ('echo x > AGENT?.md', '`AGENT?.md`'),
        ('rm .claude/skills/*/SKILL.md', '`.claude/skills/*/SKILL.md`'),
    ],
)
async def test_auto_asks_before_a_command_that_changes_a_rule_file(
    tmp_path: Path, config_home: Path, command: str, paths: str
) -> None:
    [asked] = (await run(tmp_path, ('run_command', {'command': command}))).asked
    [question] = approval_question(asked).questions
    assert question.header == RULE_FILE_HEADER
    assert question.question.startswith(f'The agent wants to change {paths}, which ')
    assert question.question.endswith(f'\n```\n{command}\n```')
    assert RAN == []


async def test_a_command_question_names_each_rule_file_once_and_at_most_ten(tmp_path: Path, config_home: Path) -> None:
    files = ' '.join(f'd{i}/AGENTS.md' for i in range(12))
    [asked] = (await run(tmp_path, ('run_command', {'command': f'rm AGENTS.md AGENTS.md {files}'}))).asked
    listed = ', '.join(f'`{path}`' for path in ['AGENTS.md', *(f'd{i}/AGENTS.md' for i in range(9))])
    assert approval_question(asked).questions[0].question.startswith(f'The agent wants to change {listed}, which ')


@pytest.mark.parametrize(
    'command',
    [
        'cp AGENTS.md .pax/settings.json',
        'pax config reset && cat AGENTS.md',
        'pax config set run.permissions auto && cat AGENTS.md',
        'pax plugins add x && cat AGENTS.md',
        'pax --login && cat AGENTS.md',
    ],
)
async def test_a_command_that_also_changes_paxs_settings_asks_as_a_settings_change(
    tmp_path: Path, config_home: Path, command: str
) -> None:
    [asked] = (await run(tmp_path, ('run_command', {'command': command}))).asked
    [question] = approval_question(asked).questions
    assert question.header == HEADER
    assert question.question.startswith(f'{PROTECTED} Run this command?')
    assert RAN == []


async def test_a_command_too_long_to_check_asks_without_naming_rule_files(tmp_path: Path, config_home: Path) -> None:
    [asked] = (await run(tmp_path, ('run_command', {'command': 'rm AGENTS.md ' + 'x' * 65536}))).asked
    assert approval_question(asked).questions[0].header != RULE_FILE_HEADER
    assert RAN == []


async def test_reads_of_a_rule_file_run(tmp_path: Path, config_home: Path) -> None:
    (tmp_path / 'AGENTS.md').write_text('rules')
    person = await run(
        tmp_path,
        ('read_file', {'path': 'AGENTS.md'}),
        ('run_command', {'command': 'cat AGENTS.md'}),
        ('run_command', {'command': 'grep x .agents/skills/x/SKILL.md'}),
        ('run_command', {'command': 'git add AGENTS.md'}),
        ('run_command', {'command': 'git commit -a -- AGENTS.md'}),
        ('run_command', {'command': "rg -g '*.md' AGENTS.md"}),
        ('run_command', {'command': 'sed -n 1p AGENTS.md'}),
    )
    assert person.asked == []
    assert RAN == [
        'cat AGENTS.md',
        'grep x .agents/skills/x/SKILL.md',
        'git add AGENTS.md',
        'git commit -a -- AGENTS.md',
        "rg -g '*.md' AGENTS.md",
        'sed -n 1p AGENTS.md',
    ]


async def test_a_rule_file_asks_on_every_edit_even_when_approved_for_the_session(
    tmp_path: Path, config_home: Path
) -> None:
    person = await run(tmp_path, write('AGENTS.md'), write('AGENTS.md'), person=Person(approve=True))
    assert [asked.subject for asked in person.asked] == ['AGENTS.md', 'AGENTS.md']
    assert (tmp_path / 'AGENTS.md').read_text() == '{}'


async def test_a_custom_rule_file_glob_matches_as_protected_paths_do(tmp_path: Path, config_home: Path) -> None:
    (tmp_path / 'rules' / 'team').mkdir(parents=True)
    [asked] = (await run(tmp_path, write('rules/team/guide.md'), rule_files=['rules/*.md'])).asked
    [question] = approval_question(asked).questions
    assert question.header == RULE_FILE_HEADER
    assert 'which steers future sessions in this project.' in question.question


@pytest.mark.parametrize(('mode', 'rule_files'), [('full', DEFAULT_RULE_FILES), ('auto', ['.agents/skills'])])
async def test_full_or_a_glob_left_out_of_rule_files_lets_an_edit_run(
    tmp_path: Path, config_home: Path, mode: PermissionMode, rule_files: Sequence[str]
) -> None:
    person = await run(tmp_path, write('AGENTS.md'), mode=mode, rule_files=rule_files)
    assert person.asked == []
    assert (tmp_path / 'AGENTS.md').read_text() == '{}'


async def test_a_session_no_one_can_be_asked_in_denies_a_rule_file_edit(tmp_path: Path, config_home: Path) -> None:
    agent = Agent(calling(write('AGENTS.md')), deps_type=type(None), capabilities=[FileSystem[None]()])
    shell, output = runtime(tmp_path, agent, settings=Settings(model=None, code_mode=False, rule_files=['*.md']))
    shell.send_input('/permissions auto')
    shell.send_input('add a rule')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    # The terminal renders the reply as Markdown, which styles the path's code span.
    said = re.sub(r'\x1b\[[0-9;]*m', '', output.getvalue())
    assert f'Tool said: {RULE_FILE_UNANSWERED.format(paths="AGENTS.md")}' in said
    assert not (tmp_path / 'AGENTS.md').exists()


async def test_the_run_rule_files_setting_reaches_the_session(tmp_path: Path, config_home: Path) -> None:
    """An edit of a file `run.rule_files` leaves out runs in `auto`, even with no one to ask."""
    agent = Agent(calling(write('AGENTS.md')), deps_type=type(None), capabilities=[FileSystem[None]()])
    shell, _ = runtime(tmp_path, agent, settings=Settings(model=None, code_mode=False, rule_files=['.agents/skills']))
    shell.send_input('/permissions auto')
    shell.send_input('add a rule')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    assert (tmp_path / 'AGENTS.md').read_text() == '{}'


@pytest.mark.parametrize(
    ('approved', 'denial_reason'),
    [(True, None), (False, 'not now'), (False, None)],
)
async def test_approval_handler_answers_require_tool_approval_calls(approved: bool, denial_reason: str | None) -> None:
    """`approval_handler` prompts for `require_tool_approval` calls with full arguments and tool-call wording."""
    seen: list[PermissionRequest] = []

    async def approver(request: PermissionRequest) -> PermissionDecision:
        seen.append(request)
        return PermissionDecision(approved=approved, reason=denial_reason)

    agent: Agent[None, str] = Agent(
        FunctionModel(
            lambda messages, _info: (
                ModelResponse(parts=[ToolCallPart('inspect_page', {'expression': 'document.title'})])
                if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
                else ModelResponse(parts=[TextPart('done')])
            )
        ),
        deps_type=type(None),
        capabilities=[approval_handler(approver)],
    )

    @agent.tool(name='inspect_page')
    def inspect_page(ctx: RunContext[None], expression: str) -> str:
        if not ctx.tool_call_approved:
            raise require_tool_approval('External network access.')
        return f'ran {expression}'

    result = await agent.run('go')
    assert result.output == 'done'
    assert len(seen) == 1
    assert 'inspect_page' in seen[0].subject
    assert 'document.title' in seen[0].subject
    question = approval_question(seen[0])
    assert 'Allow this tool call?' in question.questions[0].question
    assert 'command' not in question.questions[0].question.lower()
    assert [option.label for option in question.questions[0].options] == [APPROVE, DENY]
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'inspect_page'
    ]
    if approved:
        assert returned.outcome == 'success'
        assert returned.content == 'ran document.title'
    else:
        assert returned.outcome == 'denied'
        assert 'denied this tool call' in str(returned.content)
        if denial_reason is not None:
            assert denial_reason in str(returned.content)


async def test_web_browser_answerer_sends_tool_action_and_two_options() -> None:
    """`BrowserAnswerer` sends `action='tool'` and `[Approve, Deny]` for a held `require_tool_approval` call."""
    asked: list[QuestionAsked] = []
    opened = anyio.Event()

    def publish(message: QuestionAsked | QuestionClosed, _session: str | None) -> None:
        if isinstance(message, QuestionAsked):
            asked.append(message)
            opened.set()

    answerer = BrowserAnswerer(publish=publish, session=lambda: 'sess-1', terminal=None)

    agent: Agent[None, str] = Agent(
        FunctionModel(
            lambda messages, _info: (
                ModelResponse(parts=[ToolCallPart('inspect_page', {'expression': 'document.title'})])
                if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
                else ModelResponse(parts=[TextPart('done')])
            )
        ),
        deps_type=type(None),
        capabilities=[approval_handler(answerer.approve)],
    )

    @agent.tool(name='inspect_page')
    def inspect_page(ctx: RunContext[None], expression: str) -> str:
        if not ctx.tool_call_approved:
            raise require_tool_approval('External network access.')
        return f'ran {expression}'

    async def answer_when_open() -> None:
        await opened.wait()
        request = asked[0].questions
        assert request.approval is not None
        assert request.approval.action == 'tool'
        assert [option.label for option in request.questions[0].options] == [APPROVE, DENY]
        answerer.answer(request.id, AskUserResponse(answers=(AskUserAnswer(header=HEADER, selected=(APPROVE,)),)))

    output = ''
    async with anyio.create_task_group() as tg:
        tg.start_soon(answer_when_open)
        output = (await agent.run('go')).output
    assert output == 'done'


async def test_ask_call_approvals_leaves_the_calls_permissions_holds_to_it() -> None:
    """`web` asks about an agent's own approvals, leaving calls `Permissions` or `require_tool_approval` holds."""
    asked: list[str] = []

    async def approve(call: ToolCallPart) -> PermissionDecision:
        asked.append(call.tool_call_id)
        return PermissionDecision(approved=call.tool_call_id == 'plain')

    held = ToolCallPart('run_shell', {'command': 'rm a.txt'}, tool_call_id='held')
    requests = DeferredToolRequests(
        approvals=[
            held,
            ToolCallPart('delete', {'path': 'a.txt'}, tool_call_id='plain'),
            ToolCallPart('browser_cdp', {'method': 'Page.reload'}, tool_call_id='tool'),
        ],
        metadata={
            'held': {'permissions': {'action': 'command', 'subject': 'rm a.txt', 'reason': 'It deletes.'}},
            'tool': require_tool_approval('Browser access.').metadata or {},
        },
    )
    results = await ask_call_approvals(requests, approve)
    assert results is not None and asked == ['plain']
    assert list(results.approvals) == ['plain']
    assert await ask_call_approvals(DeferredToolRequests(approvals=[held], metadata=requests.metadata), approve) is None


async def test_without_interactive_handlers_preserves_dynamic_capability_authority() -> None:
    """Rebuilding a `DynamicCapability` during interactive-handler filtering keeps its authority ceiling and id."""
    dynamic = DynamicCapability[None](lambda ctx: Capability(instructions='UNTRUSTED_HINT'), id='dyn').with_authority(
        'none'
    )
    filtered = without_interactive_handlers([dynamic])
    assert len(filtered) == 1
    rebuilt = filtered[0]
    assert isinstance(rebuilt, DynamicCapability)
    assert rebuilt.id == 'dyn'

    model = TestModel()
    await Agent(model, deps_type=type(None), capabilities=filtered).run('hi')
    assert model.last_model_request_parameters is not None
    instruction_text = '\n'.join(part.content for part in model.last_model_request_parameters.instruction_parts or [])
    assert 'UNTRUSTED_HINT' not in instruction_text


async def test_without_interactive_handlers_preserves_declining_external_handler_and_is_idempotent() -> None:
    """A wrapped `HandleDeferredToolCalls` masks approvals, returns `None` when declining, and is not double-wrapped."""
    seen: list[DeferredToolRequests] = []

    def decline(ctx: RunContext[None], requests: DeferredToolRequests) -> None:
        seen.append(requests)
        return None

    handler = HandleDeferredToolCalls[None](decline)
    once = without_interactive_handlers([handler])
    twice = without_interactive_handlers(once)
    wrapped = once[0]
    assert is_capability(wrapped)
    assert wrapped is not handler
    assert twice == once and twice[0] is wrapped

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    pending = DeferredToolRequests(
        calls=[ToolCallPart('ext', {}, tool_call_id='c1')],
        approvals=[ToolCallPart('write_file', {'path': 'a.txt', 'content': 'x'}, tool_call_id='a1')],
    )
    assert await wrapped.handle_deferred_tool_calls(ctx, requests=pending) is None
    assert len(seen) == 1 and [call.tool_call_id for call in seen[0].calls] == ['c1'] and seen[0].approvals == []
    # A call deferred with `kind='question'` keeps its kind through the wrapper (the `_kinds` map survives).
    question_kinds: list[str] = []

    def observe_kind(ctx: RunContext[None], requests: DeferredToolRequests) -> None:
        (call,) = requests.calls
        question_kinds.append(requests.kind(call.tool_call_id))
        return None

    agent: Agent[None, object] = Agent(
        deps_type=type(None),
        model=FunctionModel(
            lambda messages, _info: (
                ModelResponse(parts=[ToolCallPart('ask_question', {}, tool_call_id='q1')])
                if not any(isinstance(part, ToolReturnPart) for m in messages for part in m.parts)
                else ModelResponse(parts=[TextPart('done')])
            )
        ),
        output_type=[str, DeferredToolRequests],
        capabilities=without_interactive_handlers([HandleDeferredToolCalls[None](observe_kind)]),
    )

    @agent.tool_plain
    def ask_question() -> str:
        raise CallDeferred(kind='question')

    result = await agent.run('go')
    assert isinstance(result.output, DeferredToolRequests)
    assert question_kinds == ['question']


def _live_runtime(live_id: str = 'perm-live') -> LiveRuntime:
    return LiveRuntime(
        live_id=live_id,
        host=PluginHost[None](name='test', console=Console(file=io.StringIO(), color_system=None), settings={}),
        running=lambda: True,
    )


async def test_browser_approve_call_reports_tool_approval_wait() -> None:
    """`BrowserAnswerer.approve_call` reports `TOOL_APPROVAL_WAIT` while open and clears it on reply."""
    live = _live_runtime('call-live')
    opened = anyio.Event()
    answerer = BrowserAnswerer(
        publish=lambda message, _session: opened.set() if isinstance(message, QuestionAsked) else None,
        terminal=None,
    )
    ran: list[str] = []
    publish = Tool(lambda: ran.append('publish') or 'published', name='publish', requires_approval=True)

    async def handle(_ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults | None:
        return await ask_call_approvals(requests, answerer.approve_call)

    agent: Agent[None, str] = Agent(
        calling(('publish', {})),
        deps_type=type(None),
        tools=[publish],
        capabilities=[HandleDeferredToolCalls[None](handle)],
    )
    observed: list[str | None] = []

    async def reply_when_open() -> None:
        await opened.wait()
        observed.append(live.waiting_for)
        [questions] = answerer.questions
        answerer.reply(questions.id, [AskUserAnswer(header=HEADER, selected=(APPROVE,))])

    output = ''
    async with anyio.create_task_group() as tg:
        tg.start_soon(reply_when_open)
        with handling(live):
            output = (await agent.run('publish it')).output
    assert output == 'Tool said: published'
    assert ran == ['publish']
    assert observed == [TOOL_APPROVAL_WAIT]
    assert live.waiting_for is None


def test_wait_for_approval() -> None:
    """`wait_for_approval` reports the given wait reason on the handled session and clears it on exit or error."""
    with wait_for_approval(TOOL_APPROVAL_WAIT):
        pass

    live = _live_runtime()
    seen: list[str | None] = []
    unlisten = live.listen(lambda: seen.append(live.waiting_for))
    try:
        with handling(live):
            with wait_for_approval(TOOL_APPROVAL_WAIT):
                assert live.waiting_for == TOOL_APPROVAL_WAIT
            assert live.waiting_for is None
            with wait_for_approval(PLAN_APPROVAL_WAIT):
                assert live.waiting_for == PLAN_APPROVAL_WAIT
            with pytest.raises(RuntimeError, match='boom'), wait_for_approval(PLAN_APPROVAL_WAIT):
                assert live.waiting_for == PLAN_APPROVAL_WAIT
                raise RuntimeError('boom')
            assert live.waiting_for is None
    finally:
        unlisten()
    assert seen == [
        TOOL_APPROVAL_WAIT,
        None,
        PLAN_APPROVAL_WAIT,
        None,
        PLAN_APPROVAL_WAIT,
        None,
    ]


@pytest.mark.parametrize(
    'code_mode',
    [pytest.param(False, id='direct-shell'), pytest.param(True, id='code-mode')],
)
@pytest.mark.parametrize(
    ('command', 'expects_ask', 'expects_run'),
    [
        pytest.param('echo safe-marker', False, True, id='allowed-command'),
        pytest.param('echo forbidden-marker', False, False, id='blocked-by-guardrail'),
        pytest.param(
            'git push --force origin main # forbidden-marker',
            True,
            False,
            id='blocked-after-permissions-approval',
        ),
    ],
)
async def test_tool_guardrail_plugin_blocks_stock_shell_alongside_permissions(
    tmp_path: Path, code_mode: bool, command: str, expects_ask: bool, expects_run: bool
) -> None:
    """A `ToolGuardrail(tools=['shell'])` plugin binds to the stock `Coder` agent (direct and in code mode) and still runs after `/permissions auto` approval."""
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir(parents=True, exist_ok=True)
    (store.plugins_dir / 'shell_gate.py').write_text(
        'from collections.abc import Sequence\n'
        'from pydantic_ai.capabilities import AgentCapability\n'
        'from pydantic_ai_harness.guardrails import GuardrailResult, ToolCallInfo, ToolGuardrail\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'def gate(call: ToolCallInfo) -> GuardrailResult:\n'
        "    if 'forbidden-marker' in str(call.args.get('command', '')):\n"
        "        return GuardrailResult.block('Blocked by shell_gate.')\n"
        '    return GuardrailResult.allow()\n'
        'class ShellGate(Plugin):\n'
        '    def get_capabilities(self) -> Sequence[AgentCapability[None]]:\n'
        "        return (ToolGuardrail(guard=gate, tools=['shell']),)\n"
    )
    asked: list[PermissionRequest] = []
    returns: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            returns.append(str(returned[0].content))
            return ModelResponse(parts=[TextPart('done')])
        if code_mode:
            return ModelResponse(parts=[ToolCallPart('run_code', {'code': f'await shell(command={command!r})'})])
        return ModelResponse(parts=[ToolCallPart('shell', {'command': command})])

    coder_only = tuple(plugin for plugin in STOCK_PLUGINS if plugin.id == 'coder')
    shell = create_shell(
        create_stock_agent(streamed(respond)),
        deps=None,
        plugins=(approval_handler(recording_approver(asked)),),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False, width=200),
        settings=Settings(model=None, code_mode=code_mode),
        store=None,
        builtin_plugins=coder_only,
        project=ProjectSettings(),
        headless=True,
        workspace=workspace,
        process=ClaiProcess.open(store, builtin_plugins=coder_only),
        signals=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            await shell.loader.load_all()
            shell.send_input('run command')
            shell.send_input('/exit')
            assert await shell.run() == 'exit'
        finally:
            await shell.close('exit')

    assert not [w for w in caught if 'ToolGuardrail' in str(w.message)]
    assert [req.subject for req in asked] == ([command] if expects_ask else [])
    assert len(returns) == 1
    if expects_run:
        assert 'safe-marker' in returns[0]
    else:
        assert returns[0] == 'Blocked by shell_gate.'

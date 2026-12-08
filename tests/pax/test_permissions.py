"""`/permissions`: the `run.permissions` mode on every run, its approval question, and the denial of last resort."""

import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent, DeferredToolRequests, RunContext, Tool, ToolDenied
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, LocalWorkspace
from pydantic_ai.exceptions import SkipToolExecution
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness._mount_guard import requires_read_only_mounts
from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserResponse
from pydantic_ai_harness.deny_unanswered import DEFAULT_MESSAGE, DenyUnanswered
from pydantic_ai_harness.permissions import (
    Approver,
    PermissionDecision,
    PermissionMode as HarnessPermissionMode,
    PermissionRequest,
)
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.sub_agents import SubAgents
from pydantic_ai_pax.builtin_plugins.ask_user_menu import QuestionMenu, TerminalAnswerer, terminal_approver
from pydantic_ai_pax.builtin_plugins.web import WebPlugin
from pydantic_ai_pax.builtin_plugins.web.live import BrowserAnswerer
from pydantic_ai_pax.builtin_plugins.web.protocol import QuestionAsked, QuestionClosed
from pydantic_ai_pax.cli import cli, headless, web
from pydantic_ai_pax.cli.headless import run_headless
from pydantic_ai_pax.config import PERMISSIONS_SETTING, PermissionMode, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, bare_screen
from pydantic_ai_pax.runtime.capability_guard import PluginGuard
from pydantic_ai_pax.runtime.permissions import (
    APPROVE,
    APPROVE_SESSION,
    DENY,
    HEADER,
    UNANSWERED,
    approval_handler,
    approval_question,
    ask_call_approvals,
    call_approval_question,
    chose_mode,
    decision,
    effective_permissions,
    floor_notice,
    proposed_diff,
    require_tool_approval,
    session_permissions,
)
from pydantic_ai_pax.runtime.process import ClaiProcess
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.speculation import SpeculationCounters
from pydantic_ai_pax.runtime.speculative_mode import speculative_capabilities
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, trust_scope, undecided_notice
from tests.pax.test_speculative_mode import streamed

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


def mounts_read_only_for(shell: SessionRuntime[None, str], ctx: RunContext[None]) -> bool:
    """Whether the capabilities `shell` runs with ask `CodeMode` to mount read-only."""
    capabilities: list[AbstractCapability[Any]] = [c for c in shell.run_plugins() if isinstance(c, AbstractCapability)]
    return requires_read_only_mounts(capabilities, ctx)


def runtime(
    tmp_path: Path,
    agent: Agent[None, str],
    plugins: Sequence[AgentCapability[None]] = (),
    *,
    trusted: bool = True,
    settings: Settings | None = None,
    store: SettingsStore | None = None,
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
        process=ClaiProcess.open(store or SettingsStore(tmp_path / 'config.db')),
        signals=False,
        trust=WorkspaceTrust(scope=trust_scope(tmp_path), trusted=trusted),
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
    assert (
        'Permissions: Auto: file edits and commands run; commands that delete, push, install, or reach the network ask first.'
        in text
    )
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


@pytest.mark.parametrize(
    ('trusted', 'chosen', 'runs'),
    [
        pytest.param(False, None, False, id='untrusted-no-choice'),
        pytest.param(False, 'full', True, id='untrusted-explicit-full'),
        pytest.param(True, None, True, id='trusted'),
    ],
)
async def test_an_untrusted_folder_is_read_only_unless_you_chose_a_mode(
    tmp_path: Path, trusted: bool, chosen: str | None, runs: bool
) -> None:
    """The folder's `rm -rf` is held, and denied where no one can be asked, unless trusted or `full` was chosen."""
    ran: list[str] = []
    settings = Settings(model=None, code_mode=False, permissions='full')  # The mode a trusted folder keeps.
    shell, output = runtime(tmp_path, removing_agent(tmp_path, ran), trusted=trusted, settings=settings)
    if chosen:
        shell.send_input(f'/permissions {chosen}')
    shell.send_input('/permissions')
    shell.send_input('clean up')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    text = output.getvalue()
    assert ran == ([COMMAND] if runs else [])
    assert (f'Tool said: {UNANSWERED}' in text) is not runs
    assert ('Permissions: Read only' in text) is not runs
    assert ('read-only' in shell.status.text()) is not runs


async def test_trusting_the_folder_lifts_the_floor_and_a_projects_mode_is_no_choice(tmp_path: Path) -> None:
    ran: list[str] = []
    settings = Settings(model=None, code_mode=False, permissions='full')  # as a project file's `full` arrives
    shell, output = runtime(tmp_path, removing_agent(tmp_path, ran), trusted=False, settings=settings)
    shell.send_input('clean up')
    shell.send_input('/trust yes')
    shell.send_input('clean up')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    assert ran == [COMMAND]
    assert f'Tool said: {UNANSWERED}' in output.getvalue()


async def test_a_supplied_agents_writable_code_mode_mounts_follow_the_mode_permissions_asks_by(
    tmp_path: Path,
) -> None:
    """`run_code` writes through its mount without a file tool, so `Permissions` can't hold those writes.

    `CodeMode` mounts read-only exactly while `Permissions` is `read-only`: on the untrusted floor until you trust the
    folder or choose a mode, and when you choose `read-only`.
    """
    shell, _ = runtime(tmp_path, Agent(TestModel(call_tools=[])), trusted=False)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    def mounts_read_only() -> bool:
        return mounts_read_only_for(shell, ctx)

    try:
        assert mounts_read_only() and effective_permissions(shell.context, shell.session.trust) == 'read-only'
        shell.context.set_setting([PERMISSIONS_SETTING, 'auto'])
        assert not mounts_read_only()
        shell.context.set_setting([PERMISSIONS_SETTING, 'read-only'])
        assert mounts_read_only()
        shell.context.set_setting([PERMISSIONS_SETTING, 'full'])
        assert not mounts_read_only()
    finally:
        await shell.close('exit')


async def test_choosing_a_mode_never_lifts_the_untrusted_floor_before_the_mode_applies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool check on another thread reads the choice and the mode: it must never see the choice with the old mode."""
    shell, _ = runtime(tmp_path, Agent(TestModel(call_tools=[])), trusted=False)
    context, trust = shell.context, shell.session.trust
    seen: list[PermissionMode] = []
    original = context._apply  # pyright: ignore[reportPrivateUsage]

    def apply(key: str, settings: Settings) -> None:
        # The moment before the new mode is applied: the old `auto` must not be what a tool check sees.
        seen.append(effective_permissions(context, trust))
        original(key, settings)

    monkeypatch.setattr(context, '_apply', apply)
    try:
        context.set_setting([PERMISSIONS_SETTING, 'read-only'])
        assert seen == ['read-only']
        assert effective_permissions(context, trust) == 'read-only'
        context.set_setting([PERMISSIONS_SETTING, 'full'])
        # The choice lifts the floor once the mode it chose applies.
        assert effective_permissions(context, trust) == 'full'
    finally:
        await shell.close('exit')


async def test_trusting_the_folder_makes_the_code_mode_mounts_writable_when_permissions_stops_asking(
    tmp_path: Path,
) -> None:
    shell, _ = runtime(tmp_path, Agent(TestModel(call_tools=[])), trusted=False)
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    try:
        assert mounts_read_only_for(shell, ctx)
        shell.session.trust = WorkspaceTrust(scope=trust_scope(tmp_path), trusted=True)
        assert not mounts_read_only_for(shell, ctx)
        assert effective_permissions(shell.context, shell.session.trust) == shell.context.settings.permissions
    finally:
        await shell.close('exit')


@pytest.mark.parametrize(
    ('trust_decision', 'chosen', 'lines', 'runs'),
    [
        (None, None, ('undecided', 'floor'), False),
        (False, None, ('floor',), False),
        (None, 'full', ('undecided',), True),
        (False, 'full', (), True),
        (True, None, (), True),
    ],
)
async def test_a_headless_run_says_when_the_untrusted_folder_made_it_read_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    trust_decision: bool | None,
    chosen: str | None,
    lines: tuple[str, ...],
    runs: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    store = SettingsStore(tmp_path / 'config.db')
    if chosen:
        store.set('run.permissions', chosen)
    if trust_decision is not None:
        store.set_workspace_trust(tmp_path.resolve(), trusted=trust_decision)
    trust = WorkspaceTrust.saved(store, tmp_path.resolve())
    notices = {'undecided': undecided_notice(trust), 'floor': floor_notice(chose_mode(store), trust)}
    ran: list[str] = []
    code = await headless.run_headless(
        text='clean up',
        settings=store.load().model_copy(update={'model': None, 'permissions': 'full'}),
        store=store,
        project=ProjectSettings(),
        agent=removing_agent(tmp_path, ran),
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ''.join(f'{notices[line]}\n' for line in lines)
    assert ran == ([COMMAND] if runs else [])


@pytest.mark.parametrize(
    ('trust_decision', 'chosen', 'floor'),
    [(None, None, True), (False, None, True), (None, 'full', False), (False, 'full', False), (True, None, False)],
)
async def test_web_launch_prints_the_floor_notice_only_for_an_untrusted_folder_you_chose_no_mode_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trust_decision: bool | None, chosen: str | None, floor: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    store = SettingsStore(tmp_path / 'config.db')
    if chosen:
        store.set('run.permissions', chosen)
    if trust_decision is not None:
        store.set_workspace_trust(tmp_path.resolve(), trusted=trust_decision)

    async def serve(shell: SessionRuntime[None, str], **_: object) -> None:
        return None

    monkeypatch.setattr(web, '_serve_web', serve)
    output = io.StringIO()
    console = Console(file=output, width=1000)
    await web.run_web(
        settings_for=cli._settings_for(store, model=None, request_limit=None),  # pyright: ignore[reportPrivateUsage]
        store=store,
        project=ProjectSettings(),
        console=console,
    )
    text = output.getvalue()
    assert ('Permissions are read-only here, as this folder is untrusted' in text) is floor


@pytest.mark.parametrize(('trusted', 'shown'), [(False, 'read-only'), (True, 'full')])
async def test_the_value_plugins_read_for_the_web_chip_is_the_effective_mode(
    tmp_path: Path, trusted: bool, shown: str
) -> None:
    settings = Settings(model=None, code_mode=False, permissions='full')
    shell, _ = runtime(tmp_path, removing_agent(tmp_path, []), trusted=trusted, settings=settings)
    assert shell.live_session.setting('run.permissions') == shown
    assert shell.live_session.setting('run.code_mode') is False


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


async def test_another_sessions_saved_mode_does_not_lift_this_sessions_floor(tmp_path: Path) -> None:
    """Session B saves `/permissions full` in the shared store; untrusted session A, which chose nothing, still asks."""
    store = SettingsStore(tmp_path / 'config.db')
    ran: list[str] = []
    first, _ = runtime(tmp_path, removing_agent(tmp_path, ran), trusted=False, store=store)
    second, _ = runtime(tmp_path, removing_agent(tmp_path, []), trusted=False, store=store)
    second.send_input('/permissions full')
    second.send_input('/exit')
    await second.run()
    assert store.overrides()['run.permissions'] == 'full'
    assert second.live_session.setting('run.permissions') == 'full'
    assert first.live_session.setting('run.permissions') == 'read-only'
    first.send_input('clean up')
    first.send_input('/exit')
    await first.run()
    assert ran == []


async def test_resetting_a_chosen_mode_brings_the_floor_back(tmp_path: Path) -> None:
    """A choice lifts the floor only while it stands: after the setting is reset, the untrusted folder holds again."""
    store = SettingsStore(tmp_path / 'config.db')
    ran: list[str] = []
    shell, output = runtime(tmp_path, removing_agent(tmp_path, ran), trusted=False, store=store)
    shell.send_input('/permissions full')
    shell.send_input('/exit')
    await shell.run()
    assert shell.live_session.setting('run.permissions') == 'full'
    shell.context.reset_setting('run.permissions')
    assert shell.live_session.setting('run.permissions') == 'read-only'
    shell.send_input('clean up')
    shell.send_input('/exit')
    await shell.run()
    assert ran == []
    assert f'Tool said: {UNANSWERED}' in output.getvalue()


async def test_a_sessions_own_permissions_choice_lifts_its_floor(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    ran: list[str] = []
    shell, _ = runtime(tmp_path, removing_agent(tmp_path, ran), trusted=False, store=store)
    shell.send_input('/permissions full')
    shell.send_input('clean up')
    shell.send_input('/exit')
    await shell.run()
    assert shell.live_session.setting('run.permissions') == 'full'
    assert ran == [COMMAND]

"""Resuming a session interrupted while waiting on an approval or question re-asks and continues."""

import io
import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from pydantic_ai import Agent, DeferredToolRequests, RunContext, Tool, ToolDenied, ToolFailed
from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.messages import (
    DeferredToolRequestsEvent,
    DeferredToolResultsEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.ask_user import (
    TIMED_OUT,
    AskUser,
    AskUserAnswer,
    AskUserRequest,
    AskUserResponse,
)
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_harness.step_persistence import StepPersistence
from pydantic_ai_pax import chat
from pydantic_ai_pax.cli.headless import run_headless
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, TurnStart
from pydantic_ai_pax.runtime.imported_sessions import ImportCatalog
from pydantic_ai_pax.runtime.pending_deferred import (
    PendingDeferredStore,
    pending_notice,
    resolve_pending_deferred,
)
from pydantic_ai_pax.runtime.permissions import UNANSWERED, approval_handler
from pydantic_ai_pax.runtime.process import ClaiProcess
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from tests.pax.test_speculative_mode import streamed

COMMAND = 'rm -rf doomed'


def _snapshot_database(source: Path, dest: Path) -> None:
    """Copy `sessions.db` mid-wait to simulate a hard crash, clearing `owner_pid` so the process appears dead."""
    with closing(sqlite3.connect(source)) as src, closing(sqlite3.connect(dest)) as dst:
        src.backup(dst)
    with closing(sqlite3.connect(dest)) as conn:
        for conversation_id, raw in conn.execute('SELECT id, metadata FROM conversations').fetchall():
            meta = json.loads(raw)
            if meta.get('owner_pid') is not None:
                meta['owner_pid'] = None
                conn.execute('UPDATE conversations SET metadata = ? WHERE id = ?', (json.dumps(meta), conversation_id))
        conn.commit()


def _shell(
    workspace: Path,
    db_dir: Path,
    agent: Agent[None, str],
    plugins: Sequence[AgentCapability[None]] = (),
) -> tuple[SessionRuntime[None, str], io.StringIO]:
    output = io.StringIO()
    process = ClaiProcess.open(SettingsStore(db_dir / 'config.db'))
    shell = create_shell(
        agent,
        deps=None,
        plugins=plugins,
        usage_limits=None,
        console=Console(file=output, force_terminal=False, width=200),
        settings=Settings(model=None, code_mode=False, session_namer=False),
        store=None,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=workspace,
        process=process,
        signals=False,
    )
    if shell.session.step_store is not None:
        shell.plugins = (*shell.plugins, StepPersistence(store=shell.session.step_store, capture_frontier=True))
    return shell, output


def _removing_agent(ran: list[str]) -> Agent[None, str]:
    """An agent that calls a shell tool held by `Permissions` in `auto` mode."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])
        return ModelResponse(parts=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='cmd-1')])

    def run_command(command: str) -> str:
        ran.append(command)
        return f'ran {command}'

    tool = Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})
    return Agent(streamed(respond), deps_type=type(None), tools=[tool])


def _mixed_batch_agent(reads: list[str], ran: list[str], seen_returns: list[Mapping[str, object]]) -> Agent[None, str]:
    """An agent emitting a completed read and an approval-gated command in the same model response (#15155)."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = {
            part.tool_name: part.content
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        }
        if 'run_command' in returns:
            seen_returns.append(returns)
            return ModelResponse(parts=[TextPart(f'read={returns.get("read_file")} cmd={returns["run_command"]}')])
        return ModelResponse(
            parts=[
                ToolCallPart('read_file', {'path': 'notes.txt'}),
                ToolCallPart('run_command', {'command': COMMAND}),
            ]
        )

    def read_file(path: str) -> str:
        reads.append(path)
        return f'contents of {path}'

    def run_command(command: str) -> str:
        ran.append(command)
        return f'ran {command}'

    shell_tool = Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})
    return Agent(streamed(respond), deps_type=type(None), tools=[Tool(read_file), shell_tool])


def _question_agent(seen_answers: list[object]) -> Agent[None, str]:
    """An agent that calls `ask_user_question` and reports the answer."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            seen_answers.append(returned[0].content)
            return ModelResponse(parts=[TextPart(f'Answered: {returned[0].content}')])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    'ask_user_question',
                    {
                        'questions': [
                            {
                                'header': 'Env',
                                'question': 'Which environment?',
                                'options': [{'label': 'staging'}, {'label': 'prod'}],
                            }
                        ]
                    },
                    tool_call_id='ask-1',
                )
            ]
        )

    return Agent(streamed(respond), deps_type=type(None))


async def _crash_while_waiting_approval(
    workspace: Path,
    db_dir: Path,
    crashed_db_dir: Path,
    agent: Agent[None, str],
) -> str:
    """Start a turn that blocks on approval, snapshot `sessions.db` mid-wait, and return the conversation ID."""
    waiting = anyio.Event()
    asked_before: list[PermissionRequest] = []

    async def park(held: PermissionRequest) -> PermissionDecision:
        asked_before.append(held)
        waiting.set()
        await anyio.sleep_forever()
        return PermissionDecision(approved=False)  # pragma: no cover

    shell, _ = _shell(workspace, db_dir, agent, plugins=(approval_handler(park),))
    conversation_id = shell.session.summary.id
    async with anyio.create_task_group() as tg:
        tg.start_soon(shell.run)
        shell.send_input('clean up')
        await waiting.wait()
        crashed_db_dir.mkdir(parents=True, exist_ok=True)
        _snapshot_database(db_dir / 'sessions.db', crashed_db_dir / 'sessions.db')
        shell.interrupts.cancel(exit_on_repeat=False)
        shell.send_input('/exit')
    await shell.close('exit')
    assert len(asked_before) == 1
    return conversation_id


@pytest.mark.parametrize('approved', [True, False], ids=['approved', 'denied'])
async def test_resume_after_crash_reasks_pending_approval(tmp_path: Path, approved: bool) -> None:
    """A session killed while waiting on approval re-asks on `/resume` and runs or denies the call."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )
    assert ran == []

    asked_after: list[PermissionRequest] = []

    async def decide(held: PermissionRequest) -> PermissionDecision:
        asked_after.append(held)
        return PermissionDecision(approved=approved, reason=None if approved else 'too risky')

    resumed, output = _shell(workspace, tmp_path / 'after', _removing_agent(ran), plugins=(approval_handler(decide),))
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert [req.subject for req in asked_after] == [COMMAND]
    if approved:
        assert ran == [COMMAND]
        assert f'Tool said: ran {COMMAND}' in output.getvalue()
    else:
        assert ran == []
        assert 'denied' in output.getvalue().lower()
        assert 'too risky' in output.getvalue()


async def test_resume_mixed_batch_preserves_completed_sibling_tool_result(tmp_path: Path) -> None:
    """Mixed batch (#15155): a sibling tool that completed before approval pause is not re-run or lost on resume."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    reads: list[str] = []
    ran: list[str] = []
    seen_returns: list[Mapping[str, object]] = []

    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _mixed_batch_agent(reads, ran, seen_returns)
    )
    assert reads == ['notes.txt']
    assert ran == []

    asked_after: list[PermissionRequest] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        asked_after.append(held)
        return PermissionDecision(approved=True)

    resumed, output = _shell(
        workspace,
        tmp_path / 'after',
        _mixed_batch_agent(reads, ran, seen_returns),
        plugins=(approval_handler(approve),),
    )
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert [req.subject for req in asked_after] == [COMMAND]
    assert reads == ['notes.txt']
    assert ran == [COMMAND]
    assert seen_returns == [{'read_file': 'contents of notes.txt', 'run_command': f'ran {COMMAND}'}]
    assert f'read=contents of notes.txt cmd=ran {COMMAND}' in output.getvalue()


async def test_startup_resume_reasks_pending_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Startup `--resume` (`chat(..., resume=ID)`) re-asks the pending approval once plugins have loaded."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )

    asked_after: list[PermissionRequest] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        asked_after.append(held)
        return PermissionDecision(approved=True)

    output = io.StringIO()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text('/exit\r')
        await chat(
            _removing_agent(ran),
            deps=None,
            plugins=(approval_handler(approve),),
            console=Console(file=output),
            store=SettingsStore(tmp_path / 'after' / 'config.db'),
            settings=Settings(model=None, code_mode=False, session_namer=False),
            resume=conversation_id,
        )

    assert [req.subject for req in asked_after] == [COMMAND]
    assert ran == [COMMAND]
    assert f'Tool said: ran {COMMAND}' in output.getvalue()


async def test_unattended_resume_denies_pending_approval_never_executes(tmp_path: Path) -> None:
    """Resuming a pending approval in an unattended session (no approval handler) denies it instead of running it."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )

    resumed, output = _shell(workspace, tmp_path / 'after', _removing_agent(ran))
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert ran == []
    assert f'Tool said: {UNANSWERED}' in output.getvalue()


async def test_resume_after_crash_reasks_pending_question(tmp_path: Path) -> None:
    """A session killed while waiting on `ask_user_question` re-asks on resume and delivers the answer."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    waiting = anyio.Event()
    seen_answers: list[object] = []

    async def park_question(request: AskUserRequest) -> AskUserResponse:
        waiting.set()
        await anyio.sleep_forever()
        return AskUserResponse(cancelled=True)  # pragma: no cover

    shell, _ = _shell(
        workspace,
        tmp_path / 'before',
        _question_agent(seen_answers),
        plugins=(AskUser(answerer=park_question),),
    )
    conversation_id = shell.session.summary.id
    async with anyio.create_task_group() as tg:
        tg.start_soon(shell.run)
        shell.send_input('deploy it')
        await waiting.wait()
        (tmp_path / 'after').mkdir(parents=True, exist_ok=True)
        _snapshot_database(tmp_path / 'before' / 'sessions.db', tmp_path / 'after' / 'sessions.db')
        shell.interrupts.cancel(exit_on_repeat=False)
        shell.send_input('/exit')
    await shell.close('exit')
    assert seen_answers == []

    asked_after: list[AskUserRequest] = []

    async def pick_staging(request: AskUserRequest) -> AskUserResponse:
        asked_after.append(request)
        return AskUserResponse(answers=(AskUserAnswer(header='Env', selected=('staging',)),))

    resumed, output = _shell(
        workspace,
        tmp_path / 'after',
        _question_agent(seen_answers),
        plugins=(AskUser(answerer=pick_staging),),
    )
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert len(asked_after) == 1
    assert asked_after[0].questions[0].header == 'Env'
    assert seen_answers == [{'Env': ['staging']}]
    assert 'staging' in output.getvalue()


async def test_cancelled_approval_resumes_on_restart_and_clears_on_new_prompt(tmp_path: Path) -> None:
    """Cancelling while waiting on approval keeps pending state for restart, while a new prompt in-place clears it."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    waiting = anyio.Event()

    async def park(held: PermissionRequest) -> PermissionDecision:
        waiting.set()
        await anyio.sleep_forever()
        return PermissionDecision(approved=False)  # pragma: no cover

    db_dir = tmp_path / 'live'
    shell, _ = _shell(workspace, db_dir, _removing_agent(ran), plugins=(approval_handler(park),))
    conversation_id = shell.session.summary.id
    async with anyio.create_task_group() as tg:
        tg.start_soon(shell.run)
        shell.send_input('clean up')
        await waiting.wait()
        shell.interrupts.cancel(exit_on_repeat=False)
        shell.send_input('/exit')
    await shell.close('exit')

    # Preview reflects the pending approval without running anything.
    probe, _ = _shell(workspace, db_dir, _removing_agent(ran))
    preview = await probe.sessions._preview(conversation_id, imports=ImportCatalog(()))  # pyright: ignore[reportPrivateUsage]
    assert 'Pending approvals: 1.' in preview
    await probe.close('exit')

    # Resuming in a fresh runtime re-asks; cancelling the re-ask drops in-memory pending without looping.
    reask_waiting = anyio.Event()

    async def park_again(held: PermissionRequest) -> PermissionDecision:
        reask_waiting.set()
        await anyio.sleep_forever()
        return PermissionDecision(approved=False)  # pragma: no cover

    cancelled_resume, _ = _shell(workspace, db_dir, _removing_agent(ran), plugins=(approval_handler(park_again),))
    await cancelled_resume.sessions.resume(conversation_id)
    assert cancelled_resume.session.pending_deferred is not None
    async with anyio.create_task_group() as tg:
        tg.start_soon(cancelled_resume.run)
        await reask_waiting.wait()
        cancelled_resume.interrupts.cancel(exit_on_repeat=False)
        cancelled_resume.send_input('/exit')
    assert cancelled_resume.session.pending_deferred is None
    await cancelled_resume.close('exit')

    # Because re-ask was cancelled before answering, SQLite still holds the pending approval for another restart.
    asked: list[PermissionRequest] = []

    async def approve_session(held: PermissionRequest) -> PermissionDecision:
        asked.append(held)
        return PermissionDecision(approved=True, remember=True)

    resumed, output = _shell(workspace, db_dir, _removing_agent(ran), plugins=(approval_handler(approve_session),))
    resumed.send_input(f'/resume {conversation_id}')
    # A second prompt running the same command succeeds without re-asking because `remember=True` carried over.
    resumed.send_input('clean up again')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert [req.subject for req in asked] == [COMMAND]
    assert ran == [COMMAND, COMMAND]
    assert f'Tool said: ran {COMMAND}' in output.getvalue()


async def test_fork_delete_clear_commit_and_headless_handle_pending_safely(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forking, deleting, clearing, committing, and headless resume never execute unapproved calls."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )

    # Forking closes the copy's history without executing anything and leaves the original pending.
    forker, _ = _shell(workspace, tmp_path / 'after', _removing_agent(ran))
    await forker.sessions.resume(conversation_id)
    assert forker.session.pending_deferred is not None
    forked = await forker.session.fork()
    assert forker.session.pending_deferred is None
    assert forked.id != conversation_id
    assert forker.session.messages[-1].state == 'interrupted'
    await forker.close('exit')

    # Headless resume denies the pending approval and continues with the new prompt.
    code = await run_headless(
        text='status update',
        settings=Settings(model=None, code_mode=False, session_namer=False),
        store=SettingsStore(tmp_path / 'after' / 'config.db'),
        project=ProjectSettings(),
        resume=conversation_id,
        agent=_removing_agent(ran),
    )
    assert code == 0
    assert ran == []
    assert f'Tool said: {UNANSWERED}' in capsys.readouterr().out

    # Deleting a saved session removes its pending_deferred row too.
    conversation_id_2 = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before2', tmp_path / 'after2', _removing_agent(ran)
    )
    deleter, _ = _shell(workspace, tmp_path / 'after2', _removing_agent(ran))
    store = deleter.session.pending_deferred_store
    assert store is not None
    assert await store.get(conversation_id_2) is not None
    await deleter.sessions.delete(conversation_id_2)
    assert await store.get(conversation_id_2) is None

    # `commit_messages` and `clear(explicit_id)` also drop any saved pending state.
    await store.save(
        deleter.session.summary.id,
        run_id='r-commit',
        requests=DeferredToolRequests(approvals=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='c1')]),
        messages=[ModelRequest(parts=[UserPromptPart('hi')])],
    )
    await deleter.session.commit_messages([ModelRequest(parts=[UserPromptPart('committed')])])
    assert await store.get(deleter.session.summary.id) is None

    explicit_id = '11111111-1111-1111-1111-111111111111'
    await store.save(
        explicit_id,
        run_id='r-clear',
        requests=DeferredToolRequests(approvals=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='c2')]),
        messages=[ModelRequest(parts=[UserPromptPart('hi')])],
    )
    await deleter.session.clear(explicit_id)
    assert await store.get(explicit_id) is None
    await deleter.close('exit')


class _CancelTurnPlugin(Plugin):
    async def on_turn_start(self, event: TurnStart) -> None:
        event.cancel('blocked by policy')


async def test_cancelled_turn_start_dismisses_pending_without_looping(tmp_path: Path) -> None:
    """If a plugin cancels `TurnStart` during pending resume, the loop dismisses in-memory pending instead of looping."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )

    output = io.StringIO()
    process = ClaiProcess.open(
        SettingsStore(tmp_path / 'after' / 'config.db'),
        builtin_plugins=(PluginSettings(id='cancel_turn', factory=f'{__name__}:{_CancelTurnPlugin.__name__}'),),
    )
    resumed = create_shell(
        _removing_agent(ran),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, force_terminal=False, width=200),
        settings=Settings(model=None, code_mode=False, session_namer=False),
        store=None,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=workspace,
        process=process,
        signals=False,
    )
    await resumed.loader.load_all()
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert ran == []
    assert 'blocked by policy' in output.getvalue()
    assert resumed.session.pending_deferred is None


async def test_pending_deferred_store_and_resolver_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover notices, lock resilience, lone surrogates, context/timeout answerers, and fail-closed fallbacks."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    call_a = ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='a1')
    call_a2 = ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='a2')
    call_q = ToolCallPart(
        'ask_user_question',
        {
            'questions': [
                {'header': 'Env', 'question': 'Which?', 'options': [{'label': 'a'}, {'label': 'b'}]},
            ]
        },
        tool_call_id='q1',
    )
    call_q2 = ToolCallPart('ask_user_question', {'questions': []}, tool_call_id='q2')
    assert pending_notice(DeferredToolRequests(approvals=[call_a])) == ' Pending approval will be re-asked.'
    assert pending_notice(DeferredToolRequests(approvals=[call_a, call_a2])) == ' Pending approvals will be re-asked.'
    assert pending_notice(DeferredToolRequests(calls=[call_q])) == ' Pending question will be re-asked.'
    assert pending_notice(DeferredToolRequests(calls=[call_q, call_q2])) == ' Pending questions will be re-asked.'
    assert (
        pending_notice(DeferredToolRequests(approvals=[call_a], calls=[call_q]))
        == ' Pending approvals and questions will be re-asked.'
    )

    # Missing database returns None and delete is a no-op.
    store = PendingDeferredStore(database=tmp_path / 'missing.db')
    assert await store.get('none') is None
    await store.delete('none')

    # Database without table returns None and delete is a no-op.
    empty_db = tmp_path / 'empty.db'
    with closing(sqlite3.connect(empty_db)):
        pass
    empty_store = PendingDeferredStore(database=empty_db)
    assert await empty_store.get('none') is None
    await empty_store.delete('none')

    # Lone surrogate in requests falls back to escaped ASCII JSON cleanly.
    surrogate_call = ToolCallPart('run_command', {'command': 'echo \ud800'}, tool_call_id='s1')
    await store.save(
        'surrogate',
        run_id='r1',
        requests=DeferredToolRequests(approvals=[surrogate_call]),
        messages=[ModelRequest(parts=[UserPromptPart('hi')])],
    )
    loaded = await store.get('surrogate')
    assert loaded is not None and loaded.requests.approvals[0].tool_call_id == 's1'

    # Lock errors are skipped gracefully; non-lock OperationalErrors still propagate.
    lock_err = sqlite3.OperationalError('database is locked')
    lock_err.sqlite_errorcode = sqlite3.SQLITE_BUSY
    other_err = sqlite3.OperationalError('disk I/O error')
    other_err.sqlite_errorcode = sqlite3.SQLITE_IOERR

    def raise_lock(*args: object, **kwargs: object) -> object:
        raise lock_err

    def raise_other(*args: object, **kwargs: object) -> object:
        raise other_err

    with monkeypatch.context() as mp:
        mp.setattr(sqlite3, 'connect', raise_lock)
        await store.save('x', run_id='r', requests=DeferredToolRequests(), messages=[])
        await store.delete('x')
    with monkeypatch.context() as mp:
        mp.setattr(sqlite3, 'connect', raise_other)
        with pytest.raises(sqlite3.OperationalError, match='disk I/O'):
            await store.save('x', run_id='r', requests=DeferredToolRequests(), messages=[])
        with pytest.raises(sqlite3.OperationalError, match='disk I/O'):
            await store.delete('x')

    # ContextAnswerer + timeout + fail-closed unanswered approval/external call + event emission.
    seen_events: list[object] = []

    async def on_event(event: object) -> None:
        seen_events.append(event)

    async def ctx_answer(ctx: RunContext[None], req: AskUserRequest) -> AskUserResponse:
        assert ctx.tool_call_id == 'q1'
        return AskUserResponse(answers=(AskUserAnswer(header='Env', selected=('a',)),))

    class EventWatcher(AbstractCapability[None]):
        async def on_event(self, ctx: RunContext[None], *, event: object) -> None:
            seen_events.append(('cap', type(event).__name__))

    ext_call = ToolCallPart('external_tool', {}, tool_call_id='ext1')
    req_batch = DeferredToolRequests(
        approvals=[call_a],
        calls=[call_q, ext_call],
        metadata={'q1': {'ask_user': 'ask_user', 'request_id': 'req-1'}},
        _kinds={'q1': 'question'},
    )
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    results = await resolve_pending_deferred(
        req_batch,
        [AskUser(answerer=ctx_answer), EventWatcher()],
        ctx,
        emit=on_event,
    )
    assert results.calls['q1'] == {'Env': ['a']}
    assert isinstance(results.calls['ext1'], ToolFailed)
    assert results.approvals['a1'] == ToolDenied(UNANSWERED)
    assert any(isinstance(e, DeferredToolRequestsEvent) for e in seen_events)
    assert any(isinstance(e, DeferredToolResultsEvent) for e in seen_events)

    # Timeout in AskUser answerer returns TIMED_OUT.
    async def slow_answer(req: AskUserRequest) -> AskUserResponse:
        await anyio.sleep_forever()
        return AskUserResponse(cancelled=True)  # pragma: no cover

    timed_out = await resolve_pending_deferred(
        DeferredToolRequests(
            calls=[call_q],
            metadata={'q1': {'ask_user': 'ask_user'}},
            _kinds={'q1': 'question'},
        ),
        [AskUser(answerer=slow_answer, timeout=0.001)],
        ctx,
    )
    assert timed_out.calls['q1'] == TIMED_OUT

    # Non-matching AskUser owner leaves the question to fail closed rather than misrouting.
    wrong_owner = await resolve_pending_deferred(
        DeferredToolRequests(
            calls=[call_q],
            metadata={'q1': {'ask_user': 'other_id'}},
            _kinds={'q1': 'question'},
        ),
        [AskUser(answerer=ctx_answer)],
        ctx,
    )
    assert isinstance(wrong_owner.calls['q1'], ToolFailed)

    # Mixed batch with ToolReturn(content=...) preserves extra user content too.
    content_seen: list[object] = []

    def respond_with_content(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = {p.tool_name: p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)}
        if 'run_command' in returns:
            content_seen.extend(
                p.content
                for m in messages
                for p in m.parts
                if isinstance(p, UserPromptPart) and p.content != 'clean up'
            )
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('rich_read', {}), ToolCallPart('run_command', {'command': COMMAND})])

    def rich_read() -> ToolReturn[str]:
        return ToolReturn(return_value='ok', content='extra attachment note')

    ran_rich: list[str] = []

    def run_cmd(command: str) -> str:
        ran_rich.append(command)
        return 'ran'

    rich_agent = Agent(
        streamed(respond_with_content),
        deps_type=type(None),
        tools=[
            Tool(rich_read),
            Tool(run_cmd, name='run_command', metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'}),
        ],
    )
    rich_cid = await _crash_while_waiting_approval(workspace, tmp_path / 'rb', tmp_path / 'ra', rich_agent)

    async def approve_once(held: PermissionRequest) -> PermissionDecision:
        return PermissionDecision(approved=True)

    rich_resumed, _ = _shell(workspace, tmp_path / 'ra', rich_agent, plugins=(approval_handler(approve_once),))
    rich_resumed.send_input(f'/resume {rich_cid}')
    rich_resumed.send_input('/exit')
    assert await rich_resumed.run() == 'exit'
    await rich_resumed.close('exit')
    assert ran_rich == [COMMAND]
    assert content_seen == ['extra attachment note']

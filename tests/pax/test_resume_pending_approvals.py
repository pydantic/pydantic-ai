"""Resuming a session interrupted while waiting on an approval or question re-asks and continues."""

import io
import json
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai_harness.ask_user import AskUser, AskUserAnswer, AskUserRequest, AskUserResponse
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_harness.step_persistence import StepPersistence
from pydantic_ai_pax import chat
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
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


def _mixed_batch_agent(reads: list[str], ran: list[str], seen_returns: list[dict[str, object]]) -> Agent[None, str]:
    """An agent emitting a completed read and an approval-gated command in the same model response (#15155)."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = {
            part.tool_call_id: part.content
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        }
        if 'cmd-1' in returns:
            seen_returns.append(returns)
            return ModelResponse(parts=[TextPart(f'read={returns.get("read-1")} cmd={returns["cmd-1"]}')])
        return ModelResponse(
            parts=[
                ToolCallPart('read_file', {'path': 'notes.txt'}, tool_call_id='read-1'),
                ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='cmd-1'),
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
    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tg:
            tg.start_soon(shell.run)
            shell.send_input('clean up')
            await waiting.wait()
            crashed_db_dir.mkdir(parents=True, exist_ok=True)
            _snapshot_database(db_dir / 'sessions.db', crashed_db_dir / 'sessions.db')
            scope.cancel()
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
    seen_returns: list[dict[str, object]] = []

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
    assert seen_returns == [{'read-1': 'contents of notes.txt', 'cmd-1': f'ran {COMMAND}'}]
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
    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tg:
            tg.start_soon(shell.run)
            shell.send_input('deploy it')
            await waiting.wait()
            (tmp_path / 'after').mkdir(parents=True, exist_ok=True)
            _snapshot_database(tmp_path / 'before' / 'sessions.db', tmp_path / 'after' / 'sessions.db')
            scope.cancel()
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

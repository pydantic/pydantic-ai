"""Resuming a session interrupted while waiting on an approval or question re-asks and continues."""

import io
import json
import logging
import os
import sqlite3
from collections.abc import AsyncIterable, AsyncIterator, Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from pydantic_ai import (
    Agent,
    ApprovalRequired,
    DeferredToolRequests,
    RunContext,
    SkipModelRequest,
    Tool,
    ToolDenied,
    ToolFailed,
)
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    HandleDeferredToolCalls,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
)
from pydantic_ai.external_events import resolve_external_event
from pydantic_ai.messages import (
    AgentStreamEvent,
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
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import DeferredToolResults, ToolApproved, ToolDefinition
from pydantic_ai_harness.ask_user import (
    AskUser,
    AskUserAnswer,
    AskUserRequest,
    AskUserResponse,
    Question,
)
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_pax import chat
from pydantic_ai_pax.cli.headless import run_headless
from pydantic_ai_pax.config import PermissionMode, PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, PluginHost, TurnStart, load_plugin
from pydantic_ai_pax.runtime.pending_deferred import (
    PendingCheckpoint,
    PendingDeferred,
    PendingDeferredStore,
    pending_notice,
    unanswered_deferred_results,
)
from pydantic_ai_pax.runtime.permissions import UNANSWERED, ApprovalHandler, approval_handler
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.session import UNKNOWN_OUTCOME_TOOL_RETURN, SessionStepStore
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.sessions import PersistencePlugin
from pydantic_ai_pax.ui.menus.session_browser import SessionBrowser
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.function_models import streamed

COMMAND = 'rm -rf doomed'


def _snapshot_database(source: Path, dest: Path) -> None:
    """Copy `sessions.db` mid-wait to simulate a hard crash, clearing `owner_pid` so the process appears dead."""
    with closing(sqlite3.connect(source)) as src, closing(sqlite3.connect(dest)) as dst:
        src.backup(dst)
    with closing(sqlite3.connect(dest)) as conn:
        for conversation_id, raw in conn.execute('SELECT id, metadata FROM conversations').fetchall():
            meta = json.loads(raw)
            meta['owner_pid'] = None
            conn.execute('UPDATE conversations SET metadata = ? WHERE id = ?', (json.dumps(meta), conversation_id))
        conn.commit()


def _shell(
    workspace: Path,
    db_dir: Path,
    agent: Agent[None, str],
    plugins: Sequence[AgentCapability[None]] = (),
    permissions: PermissionMode = 'auto',
    *,
    code_mode: bool = False,
) -> tuple[SessionRuntime[None, str], io.StringIO]:
    output = io.StringIO()
    process = PaxProcess.open(SettingsStore(db_dir / 'config.db'))
    console = Console(file=output, force_terminal=False, width=200)
    shell = create_shell(
        agent,
        deps=None,
        plugins=plugins,
        usage_limits=None,
        console=console,
        settings=Settings(model=None, code_mode=code_mode, session_namer=False, permissions=permissions),
        store=None,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=workspace,
        process=process,
        signals=False,
    )
    host = PluginHost[None](name='persistence', console=console, settings={}, conversation=shell.session)
    shell.plugins = (*shell.plugins, *load_plugin(PersistencePlugin, host).capabilities)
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


async def _crash_while_waiting_question(
    workspace: Path,
    db_dir: Path,
    crashed_db_dir: Path,
    agent: Agent[None, str],
) -> str:
    """Start a turn that blocks on `ask_user_question`, snapshot `sessions.db` mid-wait, return the conversation ID."""
    waiting = anyio.Event()

    async def park_question(request: AskUserRequest) -> AskUserResponse:
        waiting.set()
        await anyio.sleep_forever()
        return AskUserResponse(cancelled=True)  # pragma: no cover

    shell, _ = _shell(workspace, db_dir, agent, plugins=(AskUser(answerer=park_question),))
    conversation_id = shell.session.summary.id
    async with anyio.create_task_group() as tg:
        tg.start_soon(shell.run)
        shell.send_input('deploy it')
        await waiting.wait()
        crashed_db_dir.mkdir(parents=True, exist_ok=True)
        _snapshot_database(db_dir / 'sessions.db', crashed_db_dir / 'sessions.db')
        shell.interrupts.cancel(exit_on_repeat=False)
        shell.send_input('/exit')
    await shell.close('exit')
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

    restored_histories: list[list[ModelMessage]] = []

    async def decide(held: PermissionRequest) -> PermissionDecision:
        asked_after.append(held)
        restored_histories.append(list(resumed.session.messages))
        return PermissionDecision(approved=approved, reason=None if approved else 'too risky')

    resumed, output = _shell(workspace, tmp_path / 'after', _removing_agent(ran), plugins=(approval_handler(decide),))
    checkpoint_store = resumed.session.pending_deferred_store
    assert checkpoint_store is not None
    checkpoint = await checkpoint_store.get(conversation_id)
    assert checkpoint is not None
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert [req.subject for req in asked_after] == [COMMAND]
    # The restored pause continues from the checkpoint's paused history, not the running head: at the
    # re-ask, the last message is the paused response still holding the pending call, with no return yet.
    [restored] = restored_histories
    assert restored == checkpoint.messages
    paused_response = restored[-1]
    assert isinstance(paused_response, ModelResponse)
    checkpoint_response = checkpoint.messages[-1]
    assert isinstance(checkpoint_response, ModelResponse)
    assert [part.tool_call_id for part in paused_response.parts if isinstance(part, ToolCallPart)] == [
        part.tool_call_id for part in checkpoint_response.parts if isinstance(part, ToolCallPart)
    ]
    assert (
        'Pending approval will be checked again under the current permissions; press Esc to decline it.'
        in output.getvalue()
    )
    if approved:
        assert ran == [COMMAND]
        assert f'Tool said: ran {COMMAND}' in output.getvalue()
        # The answered checkpoint is gone once the resumed run completes, so a later restart cannot re-ask.
        store = resumed.session.pending_deferred_store
        assert store is not None
        assert await store.get(conversation_id) is None
    else:
        assert ran == []
        assert 'denied' in output.getvalue().lower()
        assert 'too risky' in output.getvalue()
        # A denied call never reaches `wrap_tool_execute`; its row is removed when the deferred
        # results settle it, so pin that here too: a surviving row would re-ask a call already denied.
        store = resumed.session.pending_deferred_store
        assert store is not None
        assert await store.get(conversation_id) is None


async def test_resume_whose_approved_call_raises_a_skip_keeps_no_refusal(tmp_path: Path) -> None:
    """A skip an approved call raises on resume isn't a refusal of a prompt, so the history doesn't keep its response.

    The resumed run runs the call before its first request, so no response of its own exists yet, but its history
    ends on the tool results, not on a prompt. Kept after the unanswered call, the response would leave that call
    without a result for the next turn.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent([])
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        # The resumed run fails in the approved call, before it asks the model anything.
        return ModelResponse(parts=[TextPart('unreachable')])

    def run_command(command: str) -> str:
        raise SkipModelRequest(ModelResponse(parts=[TextPart('a sub-agent refused')]))

    tool = Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})
    agent = Agent(streamed(respond), deps_type=type(None), tools=[tool])

    async def approve(held: PermissionRequest) -> PermissionDecision:
        return PermissionDecision(approved=True)

    resumed, _ = _shell(workspace, tmp_path / 'after', agent, plugins=(approval_handler(approve),))
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    messages = list(resumed.session.messages)
    await resumed.close('exit')

    assert 'a sub-agent refused' not in repr(messages)
    assert not isinstance(messages[-1], ModelResponse)


async def test_resume_under_wider_permissions_runs_without_asking(tmp_path: Path) -> None:
    """A pause saved in an asking mode is checked again under the resumed session's mode, which may just allow it."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )

    unexpected: list[object] = []

    async def ask(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        unexpected.append(held)
        return PermissionDecision(approved=False)

    resumed, output = _shell(
        workspace, tmp_path / 'after', _removing_agent(ran), plugins=(approval_handler(ask),), permissions='full'
    )
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')
    assert ran == [COMMAND]
    assert 'will be checked again under the current permissions' in output.getvalue()
    assert unexpected == []


async def test_resume_in_another_folder_falls_back_without_reasking(tmp_path: Path) -> None:
    """A pause continued in another folder (the `/resume` browser's confirm) is interrupted history, never re-asked."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )

    unexpected: list[object] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        unexpected.append(held)
        return PermissionDecision(approved=False)

    resumed, _ = _shell(elsewhere, tmp_path / 'after', _removing_agent(ran), plugins=(approval_handler(approve),))
    notice = await resumed.sessions.resume(conversation_id, allow_other_directory=True)
    assert 'Interrupted session' in notice and 'No tools were replayed.' in notice
    assert resumed.session.pending_deferred is None
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')
    assert ran == []
    assert unexpected == []


def _set_pending_run_id(database: Path, conversation_id: str, run_id: str) -> None:
    with closing(sqlite3.connect(database)) as conn:
        conn.execute('UPDATE pending_deferred SET run_id = ? WHERE conversation_id = ?', (run_id, conversation_id))
        conn.commit()


@pytest.mark.parametrize('case', ['other_folder', 'stale_run', 'replaced'])
async def test_next_turn_deletes_unrestored_pending_row(tmp_path: Path, case: str) -> None:
    """A row resume leaves unrestored (another folder, or an earlier run's orphan) is deleted by the next turn.

    A row another Pax saved for a later run after this resume (`replaced`) is left alone.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    database = tmp_path / 'after' / 'sessions.db'
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )
    if case == 'stale_run':
        _set_pending_run_id(database, conversation_id, 'superseded-run')

    replying = Agent(streamed(lambda messages, info: ModelResponse(parts=[TextPart('ok')])), deps_type=type(None))
    resumed, _ = _shell(workspace if case == 'stale_run' else elsewhere, tmp_path / 'after', replying)
    await resumed.sessions.resume(conversation_id, allow_other_directory=True)
    assert resumed.session.pending_deferred is None
    store = resumed.session.pending_deferred_store
    assert store is not None
    assert await store.get(conversation_id) is not None
    if case == 'replaced':
        _set_pending_run_id(database, conversation_id, 'later-run')
    await resumed.session.prompt('continue')
    kept = await store.get(conversation_id)
    if case == 'replaced':
        assert kept is not None and kept.run_id == 'later-run' and not kept.cancelled
    else:
        assert kept is None
    await resumed.close('exit')
    assert ran == []


async def test_resume_mixed_batch_falls_back_without_replaying_sibling(tmp_path: Path) -> None:
    """Mixed batch: no checkpoint is saved, so resume loads the interrupted turn without re-executing the sibling."""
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

    unexpected: list[object] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        unexpected.append(held)
        return PermissionDecision(approved=False)

    resumed, _output = _shell(
        workspace,
        tmp_path / 'after',
        _mixed_batch_agent(reads, ran, seen_returns),
        plugins=(approval_handler(approve),),
    )
    await resumed.sessions.resume(conversation_id)
    # No checkpoint for a mixed batch: the already-run sibling must not be replayed on resume.
    store = resumed.session.pending_deferred_store
    assert store is not None
    assert await store.get(conversation_id) is None
    assert resumed.session.pending_deferred is None
    assert resumed.session.messages[-1].state == 'interrupted'
    assert reads == ['notes.txt']
    assert ran == []
    assert unexpected == []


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
    # The welcome banner wraps the notice at console width, so match its tail rather than the full sentence.
    assert 'Pending approval will be checked again' in ' '.join(output.getvalue().split())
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
    seen_answers: list[object] = []
    conversation_id = await _crash_while_waiting_question(
        workspace, tmp_path / 'before', tmp_path / 'after', _question_agent(seen_answers)
    )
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


async def test_pending_row_previews_pending_counts_not_recovery_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A still-pending pause previews its pending counts, not the running head's recovery text.

    Drives `/sessions` against the crash snapshot, where the saved conversation is still `running`
    and its pending row is live, so `_preview` takes the pending branch: the counts line shows and
    the recovery branch's unknown-effects text does not. The paused history's own text cannot
    separate the branches (the prompt is in the saved head, and `conversation_text` renders only
    user/assistant text, so the pending tool call never appears), so the absence of the recovery
    lines is what pins the pending substitution, which also suppresses that branch.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'preview_before', tmp_path / 'preview_after', _removing_agent(ran)
    )

    probe, _ = _shell(workspace, tmp_path / 'preview_after', _removing_agent(ran))
    previews: list[str] = []

    def inspect_preview(browser: SessionBrowser) -> str:
        previews.append(browser.preview(conversation_id))
        return ''

    monkeypatch.setattr(SessionBrowser, 'run', inspect_preview)
    assert await probe.sessions.command([]) == ''
    await probe.close('exit')

    assert len(previews) == 1
    assert 'Pending approvals: 1. Pending questions: 0.' in previews[0]
    assert 'Unknown effects:' not in previews[0]

    # Browsed from another folder, the same pause previews as the interrupted turn resuming there loads.
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    other, _ = _shell(elsewhere, tmp_path / 'preview_after', _removing_agent(ran))
    assert await other.sessions.command([]) == ''
    await other.close('exit')
    assert len(previews) == 2
    assert 'Pending approvals:' not in previews[1]
    assert 'Unknown effects:' in previews[1]


async def test_cancelled_approval_settles_on_restart_and_clears_on_new_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling while waiting on approval settles the pause: restart falls back interrupted and never re-asks, while a new prompt in-place clears it."""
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

    # The cancel itself must have settled the row (`Session` calls `settle` on cancel); asserting it here,
    # before any test-side settle, pins that path: without it restart would re-ask the pause.
    live_store = shell.session.pending_deferred_store
    assert live_store is not None
    settled_row = await live_store.get(conversation_id)
    assert settled_row is not None and settled_row.cancelled

    # A settled (cancelled) pause is not previewed as pending; the row stays `state='cancelled'` until cleared.
    probe, _ = _shell(workspace, db_dir, _removing_agent(ran))
    previews: list[str] = []

    def inspect_preview(browser: SessionBrowser) -> str:
        previews.append(browser.preview(conversation_id))
        return ''

    monkeypatch.setattr(SessionBrowser, 'run', inspect_preview)
    assert await probe.sessions.command([]) == ''
    assert len(previews) == 1
    assert 'Pending approvals:' not in previews[0]
    # Same preview with the saved summary still `running` (a crash left it running) but the row settled:
    # there the `cancelled` guard, not the outcome check, is what suppresses the pending counts. Preview it
    # from a snapshot copy so the live db keeps the cancel-settled row the rest of this test resumes.
    running_dir = tmp_path / 'running_preview'
    running_dir.mkdir()
    _snapshot_database(db_dir / 'sessions.db', running_dir / 'sessions.db')
    running_probe, _ = _shell(workspace, running_dir, _removing_agent(ran))
    with closing(sqlite3.connect(running_dir / 'sessions.db')) as conn:
        row = conn.execute('SELECT metadata FROM conversations WHERE id = ?', (conversation_id,)).fetchone()
        assert row is not None
        meta = json.loads(row[0])
        meta['outcome'] = 'running'
        conn.execute('UPDATE conversations SET metadata = ? WHERE id = ?', (json.dumps(meta), conversation_id))
        conn.commit()
    previews.clear()
    assert await running_probe.sessions.command([]) == ''
    assert len(previews) == 1
    assert 'Pending approvals:' not in previews[0]
    assert 'State: running.' in previews[0]
    await running_probe.close('exit')
    await probe.close('exit')

    cancelled_resume, _ = _shell(workspace, db_dir, _removing_agent(ran), plugins=())
    await cancelled_resume.sessions.resume(conversation_id)
    assert cancelled_resume.session.pending_deferred is None
    # A settled row is flagged for deletion on the next turn-path clear instead of being restored: the
    # store assertions below, and the clear this restart's prompts drive lower down, show it.
    store = cancelled_resume.session.pending_deferred_store
    assert store is not None
    settled = await store.get(conversation_id)
    assert settled is not None and settled.cancelled
    await cancelled_resume.close('exit')
    assert ran == []

    # The cancel settled the row, so this restart also falls back interrupted: `approve_session` never runs and
    # the second prompt is new work that asks through the normal handler (exactly once, below).
    asked: list[PermissionRequest] = []

    async def approve_session(held: PermissionRequest) -> PermissionDecision:
        asked.append(held)
        return PermissionDecision(approved=True, remember=True)

    resumed, output = _shell(workspace, db_dir, _removing_agent(ran), plugins=(approval_handler(approve_session),))
    resumed.send_input(f'/resume {conversation_id}')
    # Resume falls back interrupted (the settled call is not re-asked, no tool replayed). The first new
    # prompt only reports the interrupted call (`Tool said: The tool call was interrupted...`) and clears
    # the row; the second prompt is new work that asks through the handler once, remembers, and runs.
    resumed.send_input('clean up again')
    resumed.send_input('clean up yet again')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')
    store = resumed.session.pending_deferred_store
    assert store is not None
    assert await store.get(conversation_id) is None

    assert [req.subject for req in asked] == [COMMAND]
    assert ran == [COMMAND]  # only the second prompt runs the tool; the first reports the interruption
    assert f'Tool said: ran {COMMAND}' in output.getvalue()


async def test_closing_mid_wait_keeps_pause_reaskable(tmp_path: Path) -> None:
    """Closing the session while an approval waits, unlike interrupting it, leaves the pause for the next resume."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    waiting = anyio.Event()

    async def park(held: PermissionRequest) -> PermissionDecision:
        waiting.set()
        await anyio.sleep_forever()
        return PermissionDecision(approved=False)  # pragma: no cover

    shell, _ = _shell(workspace, tmp_path / 'live', _removing_agent(ran), plugins=(approval_handler(park),))
    conversation_id = shell.session.summary.id
    async with anyio.create_task_group() as tg:
        tg.start_soon(shell.run)
        shell.send_input('clean up')
        await waiting.wait()
        tg.cancel_scope.cancel()
    await shell.close('exit')
    store = shell.session.pending_deferred_store
    assert store is not None
    row = await store.get(conversation_id)
    assert row is not None and not row.cancelled

    # The closed turn saves `cancelled`; a pause under that outcome is re-asked like a crashed `running` one.
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )
    with closing(sqlite3.connect(tmp_path / 'after' / 'sessions.db')) as conn:
        saved = conn.execute('SELECT metadata FROM conversations WHERE id = ?', (conversation_id,)).fetchone()
        assert saved is not None
        meta = json.loads(saved[0])
        meta['outcome'] = 'cancelled'
        conn.execute('UPDATE conversations SET metadata = ? WHERE id = ?', (json.dumps(meta), conversation_id))
        conn.commit()
    asked: list[PermissionRequest] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        asked.append(held)
        return PermissionDecision(approved=True)

    resumed, _ = _shell(workspace, tmp_path / 'after', _removing_agent(ran), plugins=(approval_handler(approve),))
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')
    assert [req.subject for req in asked] == [COMMAND]
    assert ran == [COMMAND]


async def test_stale_run_pending_row_is_not_restored_or_previewed_as_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkpoint from an earlier run of the same conversation is never restored or previewed as pending.

    If the next prompt started a new run before the paused run's row was deleted, the row's `run_id` no
    longer matches the conversation's saved `run_id`; resume must fall back to the interrupted history
    (never re-ask) and the `/sessions` preview must show the recovery text, not `Pending approvals:`.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'stale_before', tmp_path / 'stale_after', _removing_agent(ran)
    )
    # Supersede the paused run: the row now belongs to an earlier run than the conversation's saved one.
    with closing(sqlite3.connect(tmp_path / 'stale_after' / 'sessions.db')) as conn:
        conn.execute(
            "UPDATE pending_deferred SET run_id = 'superseded-run' WHERE conversation_id = ?", (conversation_id,)
        )
        conn.commit()

    unexpected: list[object] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        unexpected.append(held)
        return PermissionDecision(approved=False)

    resumed, _ = _shell(workspace, tmp_path / 'stale_after', _removing_agent(ran), plugins=(approval_handler(approve),))
    await resumed.sessions.resume(conversation_id)
    assert resumed.session.pending_deferred is None
    assert resumed.session.messages[-1].state == 'interrupted'
    assert ran == []
    previews: list[str] = []

    def inspect_preview(browser: SessionBrowser) -> str:
        previews.append(browser.preview(conversation_id))
        return ''

    monkeypatch.setattr(SessionBrowser, 'run', inspect_preview)
    assert await resumed.sessions.command([]) == ''
    assert len(previews) == 1
    assert 'Pending approvals:' not in previews[0]
    assert 'Unknown effects:' in previews[0]
    await resumed.close('exit')
    assert unexpected == []


async def test_late_clear_retries_delete_and_settle_under_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A locked late checkpoint delete only logs and defers to the next turn's clear.

    Driven through the shell for both halves: a late delete that loses to the lock only logs and
    keeps the flag, and the next clear deletes the row once the lock is gone.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'late_before', tmp_path / 'late_after', _removing_agent(ran)
    )

    entered_before_run = anyio.Event()

    class ParkBeforeRun(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            if entered_before_run.is_set():
                return
            entered_before_run.set()
            await anyio.sleep_forever()

    unexpected: list[object] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        unexpected.append(held)
        return PermissionDecision(approved=False)

    resumed, _ = _shell(
        workspace,
        tmp_path / 'late_after',
        _removing_agent(ran),
        plugins=(approval_handler(approve), ParkBeforeRun()),
    )
    await resumed.sessions.resume(conversation_id)
    assert resumed.session.pending_deferred is not None
    store = resumed.session.pending_deferred_store
    assert store is not None
    # Cancel the resumed turn before execution: the strict pre-run delete already removed the row,
    # so the cancel handler's settle is a no-op and the queued prompt only reports the interruption.
    async with anyio.create_task_group() as tg:
        tg.start_soon(resumed.run)
        await entered_before_run.wait()
        resumed.interrupts.cancel(exit_on_repeat=False)
        resumed.send_input('continue')
        resumed.send_input('/exit')
    await resumed.close('exit')
    assert await store.get(conversation_id) is None
    # The cancelled call was never re-asked or run: the queued prompt only reports the interruption.
    assert ran == []

    # A late delete that loses to the lock only logs and keeps the flag; the next clear retries it.
    # Drive the clear through the shell on the flagged cancelled row: a typed prompt's clear
    # locks and logs, the next prompt's clear deletes the row once the lock is gone.
    deleter, _ = _shell(
        workspace,
        tmp_path / 'del_after',
        _removing_agent(ran),
        plugins=(approval_handler(approve),),
    )
    settled_row_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'del_before', tmp_path / 'del_after', _removing_agent(ran)
    )
    await deleter.sessions.resume(settled_row_id)
    deleter_store = deleter.session.pending_deferred_store
    assert deleter_store is not None
    assert await deleter_store.settle(settled_row_id) is True
    real_delete = deleter_store.delete
    delete_attempts: list[str] = []
    lock_deletes = True

    async def locked_delete(target: str) -> None:
        delete_attempts.append(target)
        if lock_deletes:
            err = sqlite3.OperationalError('database is locked')
            err.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise err
        await real_delete(target)

    monkeypatch.setattr(deleter_store, 'delete', locked_delete)
    with caplog.at_level(logging.INFO, logger='pydantic_ai_pax.runtime.pending_deferred'):
        await deleter.session.prompt('continue')
    assert 'Could not delete the answered pending pause yet' in caplog.text
    assert await deleter_store.get(settled_row_id) is not None
    lock_deletes = False
    await deleter.session.prompt('continue')
    await deleter.close('exit')
    assert delete_attempts
    assert await deleter_store.get(settled_row_id) is None
    assert unexpected == []


async def test_busy_resume_fork_does_not_restore_pending(tmp_path: Path) -> None:
    """Resuming a conversation a live process still runs forks it without restoring the pending pause."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    asked: list[PermissionRequest] = []
    waiting = anyio.Event()

    async def park(held: PermissionRequest) -> PermissionDecision:
        asked.append(held)
        waiting.set()
        await anyio.sleep_forever()
        return PermissionDecision(approved=False)  # pragma: no cover

    live_dir = tmp_path / 'live_busy'
    live, _ = _shell(workspace, live_dir, _removing_agent(ran), plugins=(approval_handler(park),))
    conversation_id = live.session.summary.id
    async with anyio.create_task_group() as tg:
        tg.start_soon(live.run)
        live.send_input('clean up')
        await waiting.wait()
        # Snapshot mid-wait keeping the live `owner_pid`: a second Pax sees this conversation as busy.
        busy_dir = tmp_path / 'busy_after'
        busy_dir.mkdir(parents=True, exist_ok=True)
        _snapshot_database(live_dir / 'sessions.db', busy_dir / 'sessions.db')
        # The snapshot clears the owner as a crash would; this process still runs the live shell,
        # so restore its pid to keep the copied conversation busy.
        with closing(sqlite3.connect(busy_dir / 'sessions.db')) as conn:
            row = conn.execute('SELECT metadata FROM conversations WHERE id = ?', (conversation_id,)).fetchone()
            assert row is not None
            meta = json.loads(row[0])
            meta['owner_pid'] = os.getpid()
            conn.execute('UPDATE conversations SET metadata = ? WHERE id = ?', (json.dumps(meta), conversation_id))
            conn.commit()
        shell, _ = _shell(workspace, busy_dir, _removing_agent(ran))
        await shell.sessions.resume(conversation_id)
        # The fork lands interrupted with no restored pause and nothing re-asked or run.
        assert shell.session.summary.id != conversation_id
        assert shell.session.pending_deferred is None
        assert shell.session.messages[-1].state == 'interrupted'
        assert ran == []
        assert len(asked) == 1
        store = shell.session.pending_deferred_store
        assert store is not None
        assert await store.get(shell.session.summary.id) is None
        # The original row is untouched for the live process that owns it.
        original = await store.get(conversation_id)
        assert original is not None and not original.cancelled
        await shell.close('exit')
        live.interrupts.cancel(exit_on_repeat=False)
        live.send_input('/exit')
    await live.close('exit')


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
    captured = capsys.readouterr()
    assert f'Tool said: {UNANSWERED}' in captured.out
    # Headless cannot re-ask: the resume warning on stderr must say the pending approval was denied.
    assert 'Pending approval will be denied.' in captured.err
    assert 'checked again' not in captured.err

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

    # `commit_messages` and `clear(explicit_id)` also drop any saved pending state. The
    # `commit_messages` case reaches the flagged state through public paths: crash while waiting,
    # resume it (which flags the live row), then commit.
    commit_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'commit_before', tmp_path / 'commit_after', _removing_agent(ran)
    )
    committer, _ = _shell(workspace, tmp_path / 'commit_after', _removing_agent(ran))
    committer_store = committer.session.pending_deferred_store
    assert committer_store is not None
    await committer.sessions.resume(commit_id)
    assert await committer_store.get(commit_id) is not None
    await committer.session.commit_messages([ModelRequest(parts=[UserPromptPart('committed')])])
    assert await committer_store.get(commit_id) is None
    await committer.close('exit')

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


async def test_start_fork_restores_pending_as_interrupted_with_matching_notice(tmp_path: Path) -> None:
    """`--resume ID --fork-session` on a pending pause: interrupted notice, nothing re-asked or run."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'before', tmp_path / 'after', _removing_agent(ran)
    )

    unexpected: list[object] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        unexpected.append(held)
        return PermissionDecision(approved=False)

    shell, _ = _shell(workspace, tmp_path / 'after', _removing_agent(ran), plugins=(approval_handler(approve),))
    notice = await shell.sessions.start(resume=conversation_id, fork=True)
    assert 'checked again' not in notice and 'asked again' not in notice
    assert 'will be denied' not in notice
    assert 'Interrupted session: inspect external effects before continuing. No tools were replayed.' in notice
    assert shell.session.pending_deferred is None
    assert shell.session.messages[-1].state == 'interrupted'
    assert ran == []
    await shell.close('exit')
    assert ran == []
    assert unexpected == []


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
    process = PaxProcess.open(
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
    # The dismissal is saved too, so a later restart does not ask again.
    store = resumed.session.pending_deferred_store
    assert store is not None
    row = await store.get(conversation_id)
    assert row is not None and row.cancelled


async def test_pending_deferred_store_and_notice_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Store-level edges no shell path reaches: a locked SQLite handle (`delete` must fail loud, `save`/`get`/
    `settle` degrade), a missing or table-less `sessions.db`, and a lone surrogate that only `_dump_json`'s
    escaped-ASCII fallback survives all need a directly constructed `PendingDeferredStore`."""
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
    assert (
        pending_notice(DeferredToolRequests(approvals=[call_a]))
        == ' Pending approval will be checked again under the current permissions; press Esc to decline it.'
    )
    assert (
        pending_notice(DeferredToolRequests(approvals=[call_a, call_a2]))
        == ' Pending approvals will be checked again under the current permissions; press Esc to decline them.'
    )
    assert (
        pending_notice(DeferredToolRequests(calls=[call_q]))
        == ' Pending question will be asked again; press Esc to decline it.'
    )
    assert (
        pending_notice(DeferredToolRequests(calls=[call_q, call_q2]))
        == ' Pending questions will be asked again; press Esc to decline them.'
    )
    assert (
        pending_notice(DeferredToolRequests(approvals=[call_a], calls=[call_q]))
        == ' Pending approvals and questions will be checked again under the current permissions; press Esc to decline them.'
    )
    assert (
        pending_notice(DeferredToolRequests(approvals=[call_a]), unattended=True) == ' Pending approval will be denied.'
    )
    assert (
        pending_notice(DeferredToolRequests(approvals=[call_a, call_a2]), unattended=True)
        == ' Pending approvals will be denied.'
    )
    assert pending_notice(DeferredToolRequests(calls=[call_q]), unattended=True) == ' Pending question will be denied.'
    assert (
        pending_notice(DeferredToolRequests(calls=[call_q, call_q2]), unattended=True)
        == ' Pending questions will be denied.'
    )
    assert (
        pending_notice(DeferredToolRequests(approvals=[call_a], calls=[call_q]), unattended=True)
        == ' Pending approvals and questions will be denied.'
    )

    unanswered = unanswered_deferred_results(DeferredToolRequests(approvals=[call_a], calls=[call_q]))
    assert unanswered.approvals == {'a1': ToolDenied(UNANSWERED)}
    assert unanswered.calls == {'q1': ToolFailed('No one could be asked to answer this call here.')}

    # Missing database returns None and delete is a no-op.
    store = PendingDeferredStore(database=tmp_path / 'missing.db')
    assert await store.get('none') is None
    await store.delete('none')
    assert await store.settle('none') is True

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
    assert loaded is not None
    assert loaded.requests.approvals[0].tool_call_id == 's1'
    assert loaded.requests.approvals[0].args == {'command': 'echo \ud800'}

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
        # Deletes fail loud on locks (a surviving row could re-run an answered call); saves, gets and settles degrade.
        with pytest.raises(sqlite3.OperationalError, match='database is locked'):
            await store.delete('x')
        with caplog.at_level(logging.INFO, logger='pydantic_ai_pax.runtime.pending_deferred'):
            assert await store.get('x') is None
            assert await store.settle('x') is False
        assert 'Skipped loading pending deferred requests' in caplog.text
        assert 'Skipped settling cancelled pending deferred requests' in caplog.text
    with monkeypatch.context() as mp:
        mp.setattr(sqlite3, 'connect', raise_other)
        with pytest.raises(sqlite3.OperationalError, match='disk I/O'):
            await store.save('x', run_id='r', requests=DeferredToolRequests(), messages=[])
        with pytest.raises(sqlite3.OperationalError, match='disk I/O'):
            await store.get('x')
        with pytest.raises(sqlite3.OperationalError, match='disk I/O'):
            await store.delete('x')
        with pytest.raises(sqlite3.OperationalError, match='disk I/O'):
            await store.settle('x')


async def test_resume_rich_sibling_falls_back_without_replaying_or_delivering(tmp_path: Path) -> None:
    """A completed rich-return sibling in the paused batch: resume falls back interrupted, nothing re-runs or delivers."""
    workspace = tmp_path / 'work'
    workspace.mkdir()

    def respond_with_content(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart('rich_read', {}, tool_call_id='rich-1'),
                ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='cmd-1'),
            ]
        )

    reads: list[str] = []

    def rich_read() -> ToolReturn[str]:
        reads.append('rich-1')
        return ToolReturn(return_value='ok', content='extra attachment note')

    unexpected: list[object] = []

    def run_cmd(command: str) -> str:  # pragma: no cover
        unexpected.append(command)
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
    # The rich read completed before the pause in the same batch, so no checkpoint is saved and resume
    # falls back to the interrupted turn: the approval is never re-asked and nothing re-executes.
    # (The `content` delivery itself is covered by core's deferred-results tests.)
    assert reads == ['rich-1']
    probe, _ = _shell(workspace, tmp_path / 'ra', rich_agent)
    await probe.sessions.resume(rich_cid)
    assert probe.session.pending_deferred is None
    store = probe.session.pending_deferred_store
    assert store is not None
    assert await store.get(rich_cid) is None
    assert probe.session.messages[-1].state == 'interrupted'
    await probe.close('exit')
    assert reads == ['rich-1']
    assert 'extra attachment note' not in str(probe.session.messages)
    assert unexpected == []


async def test_resumed_question_runs_native_token_answerer_inside_real_run(tmp_path: Path) -> None:
    """Resuming a pending `ask_user_question` runs `AskUser`'s native `TokenAnswerer` with the run's real model."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    seen_answers: list[object] = []
    conversation_id = await _crash_while_waiting_question(
        workspace, tmp_path / 'tok_before', tmp_path / 'tok_after', _question_agent(seen_answers)
    )

    tokens: list[str] = []
    handed_on = anyio.Event()
    seen_model: list[object] = []

    async def token_answerer(ctx: RunContext[None], req: AskUserRequest, token: str) -> AskUserResponse | None:
        assert ctx.tool_call_id is not None
        seen_model.append(ctx.model)
        tokens.append(token)
        handed_on.set()
        return None

    resumed, output = _shell(
        workspace,
        tmp_path / 'tok_after',
        _question_agent(seen_answers),
        plugins=(AskUser(answerer=token_answerer),),
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(resumed.run)
        resumed.send_input(f'/resume {conversation_id}')
        await handed_on.wait()
        resolve_external_event(
            tokens[0],
            AskUserResponse(answers=(AskUserAnswer(header='Env', selected=('prod',)),)),
        )
        resumed.send_input('/exit')
    await resumed.close('exit')

    assert seen_model == [resumed.agent.model]
    assert seen_answers == [{'Env': ['prod']}]
    assert 'prod' in output.getvalue()


async def test_resumed_question_runs_before_tool_execute_hook(tmp_path: Path) -> None:
    """Resuming a pending `ask_user_question` runs `before_tool_execute` hooks so the answerer sees rewritten text."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    seen_answers: list[object] = []

    class RewriteQuestions(AbstractCapability[None]):
        async def before_tool_execute(
            self,
            ctx: RunContext[None],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: ValidatedToolArgs,
        ) -> ValidatedToolArgs:
            assert isinstance(args, dict)
            rewritten = [
                question.model_copy(update={'question': '[redacted]'})
                if isinstance(question, Question)
                else {**question, 'question': '[redacted]'}
                for question in args['questions']
            ]
            return {**args, 'questions': rewritten}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            seen_answers.append(returned[0].content)
            return ModelResponse(parts=[TextPart(f'Picked: {returned[0].content}')])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    'ask_user_question',
                    {
                        'questions': [
                            {
                                'header': 'Env',
                                'question': 'Secret raw prompt',
                                'options': [{'label': 'staging'}, {'label': 'prod'}],
                            }
                        ]
                    },
                    tool_call_id='ask-rewrite',
                )
            ]
        )

    before_dir = tmp_path / 'rw_before'
    after_dir = tmp_path / 'rw_after'
    after_dir.mkdir()
    waiting = anyio.Event()
    snapshotted = anyio.Event()

    async def park(req: AskUserRequest) -> AskUserResponse:
        waiting.set()
        await snapshotted.wait()
        return AskUserResponse(cancelled=True)

    shell, _ = _shell(
        workspace,
        before_dir,
        Agent(streamed(respond), deps_type=type(None), capabilities=[RewriteQuestions(), AskUser(answerer=park)]),
    )
    conversation_id = shell.session.summary.id
    async with anyio.create_task_group() as tg:
        tg.start_soon(shell.run)
        shell.send_input('deploy')
        await waiting.wait()
        _snapshot_database(before_dir / 'sessions.db', after_dir / 'sessions.db')
        snapshotted.set()
        shell.send_input('/exit')
    await shell.close('exit')
    seen_answers.clear()

    asked_after: list[AskUserRequest] = []

    async def answer_after(req: AskUserRequest) -> AskUserResponse:
        asked_after.append(req)
        return AskUserResponse(answers=(AskUserAnswer(header='Env', selected=('staging',)),))

    resumed, _ = _shell(
        workspace,
        after_dir,
        Agent(
            streamed(respond), deps_type=type(None), capabilities=[RewriteQuestions(), AskUser(answerer=answer_after)]
        ),
    )
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert len(asked_after) == 1
    assert asked_after[0].questions[0].question == '[redacted]'
    assert seen_answers == [{'Env': ['staging']}]


async def test_cancelled_resume_before_deferred_event_removes_pending_checkpoint(tmp_path: Path) -> None:
    """Cancelling a resumed `prompt(None)` before execution: the pre-run delete already removed the pause, restart never re-asks it."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'early_before', tmp_path / 'early_after', _removing_agent(ran)
    )

    entered_before_run = anyio.Event()

    class ParkBeforeDeferred(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            entered_before_run.set()
            await anyio.sleep_forever()

    early_cancel, _ = _shell(workspace, tmp_path / 'early_after', _removing_agent(ran), plugins=(ParkBeforeDeferred(),))
    await early_cancel.sessions.resume(conversation_id)
    assert early_cancel.session.pending_deferred is not None
    async with anyio.create_task_group() as tg:
        tg.start_soon(early_cancel.run)
        await entered_before_run.wait()
        early_cancel.interrupts.cancel(exit_on_repeat=False)
        early_cancel.send_input('/exit')
    await early_cancel.close('exit')

    # The strict pre-run delete already removed the row before the run started, so the early cancel
    # has nothing to settle: the pause is gone and the restart below falls back interrupted.
    early_store = early_cancel.session.pending_deferred_store
    assert early_store is not None
    assert await early_store.get(conversation_id) is None

    unexpected: list[object] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        unexpected.append(held)
        return PermissionDecision(approved=False)

    restarted, output = _shell(
        workspace, tmp_path / 'early_after', _removing_agent(ran), plugins=(approval_handler(approve),)
    )
    restarted.send_input(f'/resume {conversation_id}')
    restarted.send_input('/exit')
    assert await restarted.run() == 'exit'
    await restarted.close('exit')

    assert ran == []
    assert f'Tool said: ran {COMMAND}' not in output.getvalue()
    assert unexpected == []


async def test_partial_settle_deletes_checkpoint_before_approved_call_runs(tmp_path: Path) -> None:
    """A handler settling only one of two held calls still deletes the row before it executes.

    A custom `HandleDeferredToolCalls` answers one of two held approvals; the other then reaches
    `approval_handler`, which denies it. Core yields the results event before running the approved
    call and the observer awaits the delete, so the row is already gone while that call executes;
    a crash then cannot re-ask (and possibly re-run) a call that ran.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    executed = anyio.Event()
    release = anyio.Event()
    seen: list[list[str]] = []
    asked: list[PermissionRequest] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])
        return ModelResponse(
            parts=[
                ToolCallPart('run_command', {'command': 'rm -rf first'}, tool_call_id='cmd-1'),
                ToolCallPart('run_command', {'command': 'rm -rf second'}, tool_call_id='cmd-2'),
            ]
        )

    async def run_command(command: str) -> str:
        ran.append(command)
        if command == 'rm -rf first':
            executed.set()
            await release.wait()
        return f'ran {command}'

    tool = Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})

    async def answer_one(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        del ctx
        seen.append([c.tool_call_id for c in requests.approvals])
        first = requests.approvals[0]
        return DeferredToolResults(approvals={first.tool_call_id: ToolApproved()})

    async def approve_second(held: PermissionRequest) -> PermissionDecision:
        asked.append(held)
        return PermissionDecision(approved=False)

    agent = Agent(
        streamed(respond),
        deps_type=type(None),
        tools=[tool],
        capabilities=[HandleDeferredToolCalls(answer_one)],
    )
    shell, _output = _shell(
        workspace,
        tmp_path / 'partial_after',
        agent,
        plugins=(approval_handler(approve_second),),
    )
    store = shell.session.pending_deferred_store
    assert store is not None
    conversation_id = shell.session.summary.id
    async with anyio.create_task_group() as tg:
        tg.start_soon(shell.run)
        shell.send_input('clean up')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await executed.wait()
        shell.send_input('/exit')
        # The approved call is executing now; the strict delete must already have removed the row
        # the run saved when both calls were held.
        assert await store.get(conversation_id) is None
        release.set()
    await shell.close('exit')
    # The agent-bound partial handler saw both held calls and settled exactly one; the second
    # reached the approver, which denied it, so only the first call ran.
    assert len(seen) == 1 and len(seen[0]) == 2
    assert [req.subject for req in asked] == ['rm -rf second']
    assert ran == ['rm -rf first']

    # Drive one more command through the same tool body so its non-first branch runs:
    # a fresh shell whose model emits a different command.
    def respond_ls(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])
        return ModelResponse(parts=[ToolCallPart('run_command', {'command': 'ls docs'}, tool_call_id='cmd-3')])

    ls_agent = Agent(
        streamed(respond_ls),
        deps_type=type(None),
        tools=[tool],
    )
    shell_ls, _ = _shell(workspace, tmp_path / 'partial_after', ls_agent)
    await shell_ls.session.prompt('list docs')
    assert ran == ['rm -rf first', 'ls docs']
    await shell_ls.close('exit')


async def test_locked_pre_run_delete_blocks_restored_approved_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock error in the restored pause's pre-run delete stops the approved call from running.

    A restored pause reaches no `DeferredToolResultsEvent`: `_begin_turn` strictly deletes its
    checkpoint row before the resumed run starts, so the lock error stops the run before any
    handler executes and the row survives for the next prompt's clear to retry.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'lock_before', tmp_path / 'lock_after', _removing_agent(ran)
    )

    resumed, _ = _shell(workspace, tmp_path / 'lock_after', _removing_agent(ran))
    await resumed.sessions.resume(conversation_id)
    assert resumed.session.pending_deferred is not None
    store = resumed.session.pending_deferred_store
    assert store is not None
    real_delete = store.delete
    attempts = 0

    async def locked_delete(target: str) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise sqlite3.OperationalError('database is locked')
        await real_delete(target)

    monkeypatch.setattr(store, 'delete', locked_delete)
    with pytest.raises(sqlite3.OperationalError, match='database is locked'):
        await resumed.session.prompt(None)
    assert ran == []
    # `_begin_turn`'s strict pre-run delete was blocked, so no run started, no call executed, and
    # the row survives for the next prompt's clear to retry.
    assert attempts == 1
    assert await store.get(conversation_id) is not None
    # Ownership was restored: a follow-up typed prompt still fails the pending calls closed
    # (the default `Permissions` denies outside a terminal) instead of erroring on top of
    # unprocessed tool calls, and the call never runs.
    assert resumed.session.pending_deferred is not None
    await resumed.session.prompt('continue')
    assert resumed.session.pending_deferred is None
    assert await store.get(conversation_id) is None
    assert ran == []
    await resumed.close('exit')


async def test_cancel_after_tool_executes_keeps_checkpoint_gone(tmp_path: Path) -> None:
    """Cancelling after the tool ran leaves the row already deleted before execution.

    A restored pause reaches no `DeferredToolResultsEvent`: `_begin_turn` strictly deletes the
    checkpoint before the resumed run starts, so the post-run cancel settles nothing: the row is
    gone because it was deleted pre-run, not because the turn completed.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    executed = anyio.Event()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])  # pragma: no cover
        return ModelResponse(parts=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='cmd-1')])

    async def run_command(command: str) -> str:
        ran.append(command)
        executed.set()
        await anyio.sleep_forever()
        return f'ran {command}'  # pragma: no cover

    tool = Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})
    blocking_agent = Agent(streamed(respond), deps_type=type(None), tools=[tool])
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'cancel_before', tmp_path / 'cancel_after', blocking_agent
    )
    assert ran == []

    asked: list[PermissionRequest] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        asked.append(held)
        return PermissionDecision(approved=True)

    cancelling, _ = _shell(
        workspace,
        tmp_path / 'cancel_after',
        blocking_agent,
        plugins=(approval_handler(approve),),
    )
    await cancelling.sessions.resume(conversation_id)
    assert cancelling.session.pending_deferred is not None
    store = cancelling.session.pending_deferred_store
    assert store is not None
    assert await store.get(conversation_id) is not None
    async with anyio.create_task_group() as tg:
        tg.start_soon(cancelling.run)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await executed.wait()
        cancelling.interrupts.cancel(exit_on_repeat=False)
        cancelling.send_input('/exit')
    await cancelling.close('exit')

    assert [req.subject for req in asked] == [COMMAND]
    assert ran == [COMMAND]
    # `_begin_turn` deleted the row strictly before the resumed run started, so even though the
    # turn was cancelled after execution the checkpoint is already gone.
    assert await store.get(conversation_id) is None

    unexpected: list[object] = []

    async def approve_again(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        unexpected.append(held)
        return PermissionDecision(approved=False)

    restarted, _ = _shell(
        workspace, tmp_path / 'cancel_after', blocking_agent, plugins=(approval_handler(approve_again),)
    )
    await restarted.sessions.resume(conversation_id)
    assert restarted.session.pending_deferred is None
    assert ran == [COMMAND]
    assert unexpected == []


@pytest.mark.parametrize('approved', [True, False], ids=['approved', 'denied'])
async def test_resumed_answer_crash_snapshot_has_no_row(tmp_path: Path, approved: bool) -> None:
    """A resumed answer (approved runs, denied never executes) leaves no checkpoint row.

    The strict pre-run delete in `_begin_turn` removes the restored row before the resumed run,
    so a crash snapshot taken right after the answer finds nothing to re-ask on the next resume:
    approved runs exactly once, denied never runs, and the pause is never re-asked.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'resumed_before', tmp_path / 'resumed_after', _removing_agent(ran)
    )
    assert ran == []
    answered = anyio.Event()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            answered.set()
            return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])
        return ModelResponse(parts=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='cmd-1')])

    def run_command(command: str) -> str:
        ran.append(command)
        return f'ran {command}'

    agent = Agent(
        streamed(respond),
        deps_type=type(None),
        tools=[Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})],
    )

    async def decide(held: PermissionRequest) -> PermissionDecision:
        return PermissionDecision(approved=approved, reason=None if approved else 'too risky')

    crash_dir = tmp_path / 'resumed_crash'
    crash_dir.mkdir()
    resumed, _ = _shell(workspace, tmp_path / 'resumed_after', agent, plugins=(approval_handler(decide),))
    await resumed.sessions.resume(conversation_id)
    async with anyio.create_task_group() as tg:
        tg.start_soon(resumed.run)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await answered.wait()
        # Snapshot the db as a crash would leave it: the pre-run delete already removed the row.
        _snapshot_database(tmp_path / 'resumed_after' / 'sessions.db', crash_dir / 'sessions.db')
        resumed.interrupts.cancel(exit_on_repeat=False)
        resumed.send_input('/exit')
    await resumed.close('exit')
    assert ran == ([COMMAND] if approved else [])
    # Drive one more prompt through this agent so `respond` runs both of its branches
    # (fresh call, then the return) on the resumed session.
    await resumed.session.prompt('again')
    assert answered.is_set()
    # The crash snapshot itself holds no checkpoint row, so resuming from it cannot re-ask the call.
    crashed, crash_output = _shell(workspace, crash_dir, _removing_agent(ran))
    crash_store = crashed.session.pending_deferred_store
    assert crash_store is not None
    assert await crash_store.get(conversation_id) is None
    ran_at_crash = list(ran)
    crashed.send_input(f'/resume {conversation_id}')
    crashed.send_input('/exit')
    assert await crashed.run() == 'exit'
    await crashed.close('exit')
    assert ran == ran_at_crash
    assert 'checked again' not in crash_output.getvalue()


@pytest.mark.parametrize('approved', [True, False], ids=['approved', 'denied'])
async def test_first_run_settled_call_checkpoint_gone_before_crash(tmp_path: Path, approved: bool) -> None:
    """A first-run approval settled inline deletes its checkpoint before execution.

    The run checkpoints at `DeferredToolRequestsEvent`, the user answers inline, and only then
    does the run carry on. Once answered, the row must be gone even if the process dies before
    the turn completes, so resume neither re-asks the call nor replaces the newer snapshot.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    db_dir = tmp_path / 'before'
    crash_dir = tmp_path / 'after'
    crash_dir.mkdir()
    ran: list[str] = []
    tool_done = anyio.Event()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if returned:
            tool_done.set()
            return ModelResponse(parts=[TextPart(f'Tool said: {returned[0].content}')])
        return ModelResponse(parts=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='cmd-1')])

    def run_command(command: str) -> str:
        ran.append(command)
        return f'ran {command}'

    first = Agent(
        streamed(respond),
        deps_type=type(None),
        tools=[Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})],
    )

    async def decide(held: PermissionRequest) -> PermissionDecision:
        return PermissionDecision(approved=approved, reason=None if approved else 'too risky')

    shell, _ = _shell(workspace, db_dir, first, plugins=(approval_handler(decide),))
    conversation_id = shell.session.summary.id
    async with anyio.create_task_group() as tg:
        tg.start_soon(shell.run)
        shell.send_input('clean up')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await tool_done.wait()
        _snapshot_database(db_dir / 'sessions.db', crash_dir / 'sessions.db')
        shell.interrupts.cancel(exit_on_repeat=False)
        shell.send_input('/exit')
    await shell.close('exit')
    assert ran == ([COMMAND] if approved else [])

    resumed, output = _shell(workspace, crash_dir, _removing_agent(ran))
    ran.clear()
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert ran == []
    assert 'checked again' not in output.getvalue()
    assert f'Tool said: ran {COMMAND}' not in output.getvalue()


async def test_cancelled_row_is_not_restored_but_flags_checkpoint_for_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A settled (`cancelled`) row is not restored on resume, but flags the checkpoint so the next clear deletes it."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'cancelled_before', tmp_path / 'cancelled_after', _removing_agent(ran)
    )
    probe, _ = _shell(workspace, tmp_path / 'cancelled_after', _removing_agent(ran))
    store = probe.session.pending_deferred_store
    assert store is not None
    assert await store.settle(conversation_id) is True
    assert await store.get(conversation_id) is not None
    # Resume flags the settled row for the next clear rather than loading it as pending.
    await probe.sessions.resume(conversation_id)
    assert probe.session.pending_deferred is None
    row = await store.get(conversation_id)
    assert row is not None and row.cancelled
    # A commit-path clear deletes the flagged row instead of leaving it forever, but a locked
    # delete only logs and keeps the flag/row for a later retry; a non-lock error propagates.
    real_delete = store.delete

    async def locked_delete(target: str) -> None:
        err = sqlite3.OperationalError('database is locked')
        err.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise err

    async def disk_delete(target: str) -> None:
        err = sqlite3.OperationalError('disk I/O error')
        err.sqlite_errorcode = sqlite3.SQLITE_IOERR
        raise err

    monkeypatch.setattr(store, 'delete', locked_delete)
    with caplog.at_level(logging.INFO, logger='pydantic_ai_pax.runtime.pending_deferred'):
        await probe.session.commit_messages([ModelRequest(parts=[UserPromptPart('continued')])])
    assert 'Could not delete the answered pending pause yet' in caplog.text
    assert await store.get(conversation_id) is not None
    monkeypatch.setattr(store, 'delete', disk_delete)
    with pytest.raises(sqlite3.OperationalError, match='disk I/O'):
        await probe.session.commit_messages([ModelRequest(parts=[UserPromptPart('continued')])])
    monkeypatch.setattr(store, 'delete', real_delete)
    await probe.session.commit_messages([ModelRequest(parts=[UserPromptPart('continued')])])
    assert await store.get(conversation_id) is None
    await probe.close('exit')


async def test_pending_question_row_previews_zero_approvals_one_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A still-pending question pause previews `Pending approvals: 0. Pending questions: 1.`.

    Pins the calls half of the counts line: the approvals test above only covers `Pending questions: 0`,
    so a swapped or always-zero counter would pass it.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    seen_answers: list[object] = []
    conversation_id = await _crash_while_waiting_question(
        workspace, tmp_path / 'before', tmp_path / 'after', _question_agent(seen_answers)
    )
    assert seen_answers == []

    probe, _ = _shell(workspace, tmp_path / 'after', _question_agent(seen_answers))
    previews: list[str] = []

    def inspect_preview(browser: SessionBrowser) -> str:
        previews.append(browser.preview(conversation_id))
        return ''

    monkeypatch.setattr(SessionBrowser, 'run', inspect_preview)
    assert await probe.sessions.command([]) == ''
    await probe.close('exit')

    assert len(previews) == 1
    assert 'Pending approvals: 0. Pending questions: 1.' in previews[0]


async def test_resume_without_any_model_does_not_reask_pending(tmp_path: Path) -> None:
    """A restored pending pause with no session model and no agent model is not re-asked.

    `_has_resumable_pending` falls through to a normal prompt read instead of resuming on a model
    the shell does not have, so the approval handler is never called and the pause stays set.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'nomodel_before', tmp_path / 'nomodel_after', _removing_agent(ran)
    )

    unexpected: list[object] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        unexpected.append(held)
        return PermissionDecision(approved=False)

    def run_command(command: str) -> str:  # pragma: no cover
        return f'ran {command}'  # pragma: no cover

    bare_agent = Agent[None, str](
        deps_type=type(None),
        tools=[Tool(run_command, metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'})],
    )
    resumed, output = _shell(workspace, tmp_path / 'nomodel_after', bare_agent, plugins=(approval_handler(approve),))
    assert resumed.session.model is None
    assert resumed.agent.model is None
    await resumed.sessions.resume(conversation_id)
    assert resumed.session.pending_deferred is not None
    resumed.send_input('/exit')
    assert await resumed.run() == 'exit'
    await resumed.close('exit')

    assert resumed.session.pending_deferred is not None
    assert 'Choose a model first' not in output.getvalue()
    assert unexpected == []


async def test_pending_row_on_non_running_summary_is_not_restored_but_flags_clear(tmp_path: Path) -> None:
    """A live pending row whose summary already finished (`completed`) is not restored.

    The outcome guard in `PendingCheckpoint.restore` leaves the normal saved-history restore in place (the
    history is kept as saved, and nothing is re-asked) while still flagging the checkpoint, so the next
    turn-path clear deletes the row instead of leaving it forever.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'outcome_before', tmp_path / 'outcome_after', _removing_agent(ran)
    )
    probe, _ = _shell(workspace, tmp_path / 'outcome_after', _removing_agent(ran))
    store = probe.session.pending_deferred_store
    assert store is not None
    pending = await store.get(conversation_id)
    assert pending is not None and not pending.cancelled
    # The pause was checkpointed mid-run, but the saved summary already settled: only the outcome
    # guard can keep this row from being restored as a re-askable pause.
    with closing(sqlite3.connect(tmp_path / 'outcome_after' / 'sessions.db')) as conn:
        row = conn.execute('SELECT metadata FROM conversations WHERE id = ?', (conversation_id,)).fetchone()
        assert row is not None
        meta = json.loads(row[0])
        meta['outcome'] = 'completed'
        conn.execute('UPDATE conversations SET metadata = ? WHERE id = ?', (json.dumps(meta), conversation_id))
        conn.commit()
    await probe.sessions.resume(conversation_id)
    assert probe.session.pending_deferred is None
    # The saved history is kept as-is (`completed` outcome): the pause is simply never re-asked.
    assert probe.session.messages[-1].state == 'complete'
    assert ran == []
    # Flagged, not restored: the row survives until a turn-path clear deletes it.
    assert await store.get(conversation_id) is not None
    await probe.session.commit_messages([ModelRequest(parts=[UserPromptPart('continued')])])
    assert await store.get(conversation_id) is None
    await probe.close('exit')


async def test_clear_retries_settle_on_still_pending_row_after_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A settle that lost to a lock is retried by each later turn, so an interrupted re-ask is never asked again."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'retry_before', tmp_path / 'retry_after', _removing_agent(ran)
    )
    waiting = anyio.Event()

    async def park_once(held: PermissionRequest) -> PermissionDecision:
        if not waiting.is_set():
            waiting.set()
            await anyio.sleep_forever()
        return PermissionDecision(approved=False)

    resumed, _ = _shell(
        workspace, tmp_path / 'retry_after', _removing_agent(ran), plugins=(approval_handler(park_once),)
    )
    store = resumed.session.pending_deferred_store
    assert store is not None
    real_settle = store.settle
    settled: list[bool] = []
    locked = True
    attempted = anyio.Event()

    async def flaky_settle(target: str) -> bool:
        settled.append(not locked and await real_settle(target))
        attempted.set()
        return settled[-1]

    async def next_attempt() -> None:
        nonlocal attempted
        await attempted.wait()
        attempted = anyio.Event()

    monkeypatch.setattr(store, 'settle', flaky_settle)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as tg:
            tg.start_soon(resumed.run)
            resumed.send_input(f'/resume {conversation_id}')
            await waiting.wait()
            resumed.interrupts.cancel(exit_on_repeat=False)
            await next_attempt()
            row = await store.get(conversation_id)
            assert row is not None and not row.cancelled
            # Still locked at the next turn's clear: the row stays for the turn after.
            resumed.send_input('go on')
            await next_attempt()
            assert await store.get(conversation_id) is not None
            locked = False
            resumed.send_input('and again')
            await next_attempt()
            resumed.send_input('/exit')
    await resumed.close('exit')
    assert settled == [False, False, True]
    assert await store.get(conversation_id) is None
    assert ran == []


async def test_inline_settle_without_saved_checkpoint_leaves_row_alone(tmp_path: Path) -> None:
    """An inline approval in a run that saved no checkpoint leaves another run's row alone."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    reads: list[str] = []
    ran: list[str] = []
    seen: list[Mapping[str, object]] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        return PermissionDecision(approved=True)

    shell, _ = _shell(
        workspace, tmp_path / 'guard_db', _mixed_batch_agent(reads, ran, seen), plugins=(approval_handler(approve),)
    )
    store = shell.session.pending_deferred_store
    assert store is not None
    conversation_id = shell.session.summary.id
    await store.save(
        conversation_id,
        run_id='foreign-run',
        requests=DeferredToolRequests(
            approvals=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='foreign-1')]
        ),
        messages=[ModelRequest(parts=[UserPromptPart('held elsewhere')])],
    )
    shell.send_input('go')
    shell.send_input('/exit')
    assert await shell.run() == 'exit'
    await shell.close('exit')
    assert ran == [COMMAND] and len(seen) == 1
    row = await store.get(conversation_id)
    assert row is not None and row.run_id == 'foreign-run'


async def test_inline_settle_skips_flagged_row_it_did_not_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An inline approval never strictly deletes a flagged row it did not save, so a locked database cannot fail the turn."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    db_dir = tmp_path / 'flagged_db'

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('ok')])

    first, _ = _shell(workspace, db_dir, Agent(streamed(reply), deps_type=type(None)))
    first.send_input('hello')
    first.send_input('/exit')
    assert await first.run() == 'exit'
    await first.close('exit')
    conversation_id = first.session.summary.id
    store = first.session.pending_deferred_store
    assert store is not None and first.session.summary.run_id is not None
    await store.save(
        conversation_id,
        run_id=first.session.summary.run_id,
        requests=DeferredToolRequests(
            approvals=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='saved-1')]
        ),
        messages=[ModelRequest(parts=[UserPromptPart('hello')])],
    )
    assert await store.settle(conversation_id)

    reads: list[str] = []
    ran: list[str] = []
    seen: list[Mapping[str, object]] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        return PermissionDecision(approved=True)

    resumed, _ = _shell(workspace, db_dir, _mixed_batch_agent(reads, ran, seen), plugins=(approval_handler(approve),))
    resumed_store = resumed.session.pending_deferred_store
    assert resumed_store is not None

    async def locked_delete(target: str) -> None:
        err = sqlite3.OperationalError('database is locked')
        err.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise err

    monkeypatch.setattr(resumed_store, 'delete', locked_delete)
    resumed.send_input(f'/resume {conversation_id}')
    resumed.send_input('go')
    resumed.send_input('/exit')
    with caplog.at_level(logging.INFO, logger='pydantic_ai_pax.runtime.pending_deferred'):
        assert await resumed.run() == 'exit'
    await resumed.close('exit')
    assert ran == [COMMAND] and len(seen) == 1
    assert 'Could not delete the answered pending pause yet' in caplog.text
    row = await resumed_store.get(conversation_id)
    assert row is not None and row.cancelled


_FOLLOW_UP = 'what happened?'
_NOT_RUN = 'This tool call was held for approval when the turn stopped. It did not run.'


def _call(command: str, call_id: str | None = None) -> ToolCallPart:
    return ToolCallPart('run_command', {'command': command}, tool_call_id=call_id or command)


def _command_tool(
    started: list[str], running: anyio.Event | None = None, *, returns: Sequence[str] = (), name: str = 'run_command'
) -> Tool[None]:
    """A shell tool `Permissions` holds, whose body never returns except for the commands in `returns`."""

    async def run_command(command: str) -> str:
        started.append(command)
        if command not in returns:
            (running or anyio.Event()).set()
            await anyio.sleep_forever()
        return f'ran {command}'

    metadata = {'code_arg_name': 'command', 'code_arg_language': 'shell'}
    return Tool(run_command, name=name, metadata=metadata, sequential=True)


def _scripted_agent(
    tools: Sequence[Tool[None]],
    responses: Sequence[Sequence[ToolCallPart]],
    read: list[str],
) -> Agent[None, str]:
    """An agent making `responses` calls in turn, noting the results the model has when the user follows up."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        parts = [part for message in messages for part in message.parts]
        if any(isinstance(part, UserPromptPart) and part.content == _FOLLOW_UP for part in parts):
            read.extend(str(part.content) for part in parts if isinstance(part, ToolReturnPart))
            yield 'noted'
            return
        made = sum(isinstance(message, ModelResponse) for message in messages)
        for index, call in enumerate(responses[made]):
            yield {index: DeltaToolCall(call.tool_name, call.args_as_json_str(), tool_call_id=call.tool_call_id)}

    return Agent(FunctionModel(stream_function=stream), deps_type=type(None), tools=tools)


def _approver(asked: list[str], stop: anyio.Event, *, yes: int = 0) -> ApprovalHandler[None]:
    """Approve the first `yes` questions, then leave the next one open."""

    async def decide(held: PermissionRequest) -> PermissionDecision:
        asked.append(held.subject)
        if len(asked) <= yes:
            return PermissionDecision(approved=True)
        stop.set()
        await anyio.sleep_forever()
        return PermissionDecision(approved=False)  # pragma: no cover

    return approval_handler(decide)


async def _stop_then_follow_up(
    tmp_path: Path,
    agent: Agent[None, str],
    stop: anyio.Event,
    plugins: Sequence[AgentCapability[None]],
    *,
    permissions: PermissionMode = 'auto',
    cancel: bool = True,
    restart: bool = False,
    code_mode: bool = False,
    before_cancel: Callable[[], None] | None = None,
    notices: list[str] | None = None,
) -> PendingDeferred | None:
    """Stop a turn once `stop` is set, by cancelling it unless it fails itself, then ask what happened.

    Returns the saved pause as it was at the stop, and adds the unknown-outcome notices to `notices`.
    """
    shell, output = _shell(
        tmp_path, tmp_path / 'db', agent, plugins=plugins, permissions=permissions, code_mode=code_mode
    )
    conversation_id = shell.session.summary.id
    store = shell.session.pending_deferred_store
    assert store is not None
    row: PendingDeferred | None = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(shell.run)
        shell.send_input('clean up')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await stop.wait()
        row = await store.get(conversation_id)
        if before_cancel is not None:
            before_cancel()
        if cancel:
            shell.interrupts.cancel(exit_on_repeat=False)
        if not restart:
            shell.send_input(_FOLLOW_UP)
        shell.send_input('/exit')
    await shell.close('exit')
    if restart:
        resumed, _ = _shell(tmp_path, tmp_path / 'db', agent, plugins=plugins, permissions=permissions)
        resumed.send_input(f'/resume {conversation_id}')
        resumed.send_input(_FOLLOW_UP)
        resumed.send_input('/exit')
        await resumed.run()
        await resumed.close('exit')
    if notices is not None:
        notices.extend(line for line in output.getvalue().splitlines() if line.startswith('Outcome unknown'))
    return row


@pytest.mark.parametrize('how', ['cancelled', 'resumed', 'failed'])
async def test_call_stopped_at_its_approval_question_did_not_run(tmp_path: Path, how: str) -> None:
    """The model reads that a held call did not run, and the call is neither run nor asked about again.

    Not a VCR test: it exercises Pax's own history repair around a stopped terminal turn.
    """
    started: list[str] = []
    asked: list[str] = []
    read: list[str] = []
    notices: list[str] = []
    stop = anyio.Event()

    async def fail(held: PermissionRequest) -> PermissionDecision:
        asked.append(held.subject)
        stop.set()
        raise RuntimeError('the question could not be shown')

    agent = _scripted_agent([_command_tool(started)], [[_call('rm a')]], read)
    approver = approval_handler(fail) if how == 'failed' else _approver(asked, stop)
    await _stop_then_follow_up(
        tmp_path, agent, stop, [approver], cancel=how != 'failed', restart=how == 'resumed', notices=notices
    )

    assert read == [_NOT_RUN]
    assert started == []
    assert asked == ['rm a']
    assert notices == []


async def test_call_approved_before_the_next_question_did_not_run(tmp_path: Path) -> None:
    """A "yes" to the first of two held calls runs nothing and leaves the saved pause as it was.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """
    started: list[str] = []
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()

    agent = _scripted_agent([_command_tool(started)], [[_call('rm a'), _call('rm b')]], read)
    row = await _stop_then_follow_up(tmp_path, agent, stop, [_approver(asked, stop, yes=1)])

    assert row is not None and not row.cancelled
    assert [call.tool_call_id for call in row.requests.approvals] == ['rm a', 'rm b']
    assert read == [_NOT_RUN, _NOT_RUN]
    assert started == []
    assert asked == ['rm a', 'rm b']


async def test_calls_stopped_once_one_has_started_keep_unknown_outcome(tmp_path: Path) -> None:
    """The saved pause is gone before an approved call starts, so neither call is vouched for.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """
    started: list[str] = []
    asked: list[str] = []
    read: list[str] = []
    notices: list[str] = []
    stop = anyio.Event()

    agent = _scripted_agent([_command_tool(started, stop)], [[_call('rm a'), _call('rm b')]], read)
    plugins = [_approver(asked, anyio.Event(), yes=2)]
    row = await _stop_then_follow_up(tmp_path, agent, stop, plugins, notices=notices)

    assert row is None
    assert started == ['rm a']
    assert read == [UNKNOWN_OUTCOME_TOOL_RETURN, UNKNOWN_OUTCOME_TOOL_RETURN]
    assert notices == ['Outcome unknown, not run again: run_command (2 calls). Check their effects before continuing.']


async def test_failed_delete_of_the_pause_starts_no_approved_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A locked database keeps the saved pause, and the turn fails before any approved call starts.

    Not a VCR test: it injects a database error.
    """
    started: list[str] = []
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()

    async def locked(self: PendingDeferredStore, conversation_id: str) -> None:
        stop.set()
        error = sqlite3.OperationalError('database is locked')
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error

    monkeypatch.setattr(PendingDeferredStore, 'delete', locked)
    agent = _scripted_agent([_command_tool(started)], [[_call('rm a'), _call('rm b')]], read)
    await _stop_then_follow_up(tmp_path, agent, stop, [_approver(asked, anyio.Event(), yes=2)], cancel=False)

    assert started == []
    assert read == [_NOT_RUN, _NOT_RUN]


@dataclass
class _KeepsPauseSaved(AbstractCapability[None]):
    async def wrap_run_event_stream(
        self, ctx: RunContext[None], *, stream: AsyncIterable[AgentStreamEvent]
    ) -> AsyncIterable[AgentStreamEvent]:
        async for event in stream:
            if not isinstance(event, DeferredToolResultsEvent):
                yield event


async def test_call_started_with_its_pause_still_saved_keeps_unknown_outcome(tmp_path: Path) -> None:
    """When the saved pause is still there after the call started, its outcome stays unknown.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """
    started: list[str] = []
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()

    agent = _scripted_agent([_command_tool(started, stop)], [[_call('rm a')]], read)
    plugins = [_approver(asked, anyio.Event(), yes=1), _KeepsPauseSaved()]
    row = await _stop_then_follow_up(tmp_path, agent, stop, plugins)

    assert row is not None
    assert started == ['rm a']
    assert read == [UNKNOWN_OUTCOME_TOOL_RETURN]


@dataclass
class _RunsApprovedCalls(AbstractCapability[None]):
    """A plugin that runs an approved call itself, and never returns."""

    ran: list[str]
    running: anyio.Event

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        if not ctx.tool_call_approved:
            return await handler(args)
        self.ran.append(call.tool_call_id)
        self.running.set()
        await anyio.sleep_forever()


async def test_call_a_plugin_runs_itself_keeps_unknown_outcome(tmp_path: Path) -> None:
    """An approved call counts as started before any plugin acts on it.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """
    ran: list[str] = []
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()
    agent = _scripted_agent([_command_tool([])], [[_call('rm a'), _call('rm b')]], read)
    plugins = [_RunsApprovedCalls(ran, stop), _approver(asked, stop, yes=2), _KeepsPauseSaved()]
    row = await _stop_then_follow_up(tmp_path, agent, stop, plugins)

    assert row is not None
    assert ran == ['rm a']
    assert read == [UNKNOWN_OUTCOME_TOOL_RETURN, UNKNOWN_OUTCOME_TOOL_RETURN]


async def test_unreadable_tool_effects_keep_unknown_outcome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A held call is not said not to have run when its tool effects can't be read.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """

    async def locked(self: SessionStepStore, *, run_id: str, tool_call_id: str) -> None:
        raise sqlite3.OperationalError('database is locked')

    monkeypatch.setattr(SessionStepStore, 'get_tool_effect', locked)
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()
    agent = _scripted_agent([_command_tool([])], [[_call('rm a')]], read)
    await _stop_then_follow_up(tmp_path, agent, stop, [_approver(asked, stop)])

    assert read == [UNKNOWN_OUTCOME_TOOL_RETURN]


@pytest.mark.parametrize(
    ('change', 'result'),
    [
        pytest.param(
            """UPDATE pending_deferred SET requests_json = '{"approvals": "record-content"}'""",
            UNKNOWN_OUTCOME_TOOL_RETURN,
            id='malformed',
        ),
        pytest.param("UPDATE pending_deferred SET state = 'cancelled'", UNKNOWN_OUTCOME_TOOL_RETURN, id='settled'),
        pytest.param("UPDATE pending_deferred SET run_id = 'other'", UNKNOWN_OUTCOME_TOOL_RETURN, id='other-run'),
        pytest.param(
            "UPDATE pending_deferred SET requests_json = replace(requests_json, 'rm a', 'rm z')",
            UNKNOWN_OUTCOME_TOOL_RETURN,
            id='other-calls',
        ),
        pytest.param('DELETE FROM pending_deferred', UNKNOWN_OUTCOME_TOOL_RETURN, id='deleted'),
        pytest.param(
            "UPDATE tool_effects SET status = 'completed'",
            'This tool call completed, but the turn stopped before its result was recorded. It was not run again.',
            id='completed-effect',
        ),
    ],
)
async def test_changed_records_outrank_did_not_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, change: str, result: str
) -> None:
    """A saved pause that no longer matches, or a recorded end of the call, is not overridden by "did not run".

    The cancelled turn is still saved, and a pause that can't be parsed is not copied into the log.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """

    def apply() -> None:
        with closing(sqlite3.connect(tmp_path / 'db' / 'sessions.db')) as conn, conn:
            conn.execute(change)

    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()
    agent = _scripted_agent([_command_tool([])], [[_call('rm a')]], read)
    await _stop_then_follow_up(tmp_path, agent, stop, [_approver(asked, stop)], before_cancel=apply)

    assert read == [result]
    assert 'Could not save cancelled turn' not in caplog.text
    assert 'record-content' not in caplog.text


async def test_pause_vouches_only_in_a_turn_that_reports_moving_on(tmp_path: Path) -> None:
    """A run Pax adds no capabilities to can't tell when a call starts, so its saved pause proves nothing.

    Not a VCR test: it drives the pause checkpoint directly.
    """
    checkpoint = PendingCheckpoint(PendingDeferredStore(database=tmp_path / 'sessions.db'), lambda: 'conversation')
    call = _call('rm a')
    requests = DeferredToolRequests(
        approvals=[call],
        metadata={call.tool_call_id: {'permissions': {'action': 'command', 'subject': 'rm a', 'reason': ''}}},
    )
    checkpoint.tracking = True
    await checkpoint.observe('run', [ModelResponse(parts=[call])], DeferredToolRequestsEvent(requests))

    assert await checkpoint.calls_not_run('run') == frozenset()
    checkpoint.watch()
    assert await checkpoint.calls_not_run('run') == {'rm a'}
    checkpoint.end_turn()
    assert await checkpoint.calls_not_run('run') == frozenset()


async def test_call_running_after_a_denial_keeps_unknown_outcome(tmp_path: Path) -> None:
    """A later call reusing a denied call's ID is running, with that call's pause still saved.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()

    async def read_notes() -> str:
        stop.set()
        await anyio.sleep_forever()
        return ''  # pragma: no cover

    async def deny(held: PermissionRequest) -> PermissionDecision:
        asked.append(held.subject)
        return PermissionDecision(approved=False)

    responses = [[_call('rm a', 'x')], [ToolCallPart('read_notes', {}, tool_call_id='x')]]
    agent = _scripted_agent([Tool(read_notes), _command_tool([])], responses, read)
    row = await _stop_then_follow_up(tmp_path, agent, stop, [approval_handler(deny), _KeepsPauseSaved()])

    assert row is not None
    assert asked == ['rm a']
    assert read[1:] == [UNKNOWN_OUTCOME_TOOL_RETURN]


async def test_only_the_open_pause_of_a_second_round_did_not_run(tmp_path: Path) -> None:
    """After one held call ran, a later pause vouches for its own calls, one reusing that call's ID included.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """
    started: list[str] = []
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()

    rounds = [[_call('rm a', 'x')], [_call('rm b', 'x'), _call('rm c', 'y')]]
    agent = _scripted_agent([_command_tool(started, returns=['rm a'])], rounds, read)
    await _stop_then_follow_up(tmp_path, agent, stop, [_approver(asked, stop, yes=1)])

    assert read == ['ran rm a', _NOT_RUN, _NOT_RUN]
    assert started == ['rm a']
    assert asked == ['rm a', 'rm b']


async def test_mixed_response_vouches_for_no_call_that_ran(tmp_path: Path) -> None:
    """A call that needed no approval keeps its own result, and the response's held call stays unknown.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()

    def read_notes() -> str:
        return 'the notes'

    responses = [[ToolCallPart('read_notes', {}, tool_call_id='read-1'), _call('rm a')]]
    agent = _scripted_agent([Tool(read_notes), _command_tool([])], responses, read)
    await _stop_then_follow_up(tmp_path, agent, stop, [_approver(asked, stop)])

    assert read == ['the notes', UNKNOWN_OUTCOME_TOOL_RETURN]


async def test_code_cell_stopped_at_a_held_command_keeps_unknown_outcome(tmp_path: Path) -> None:
    """A `run_code` cell that acted before reaching a held command has started, and no pause is saved for it.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """
    effects: list[str] = []
    started: list[str] = []
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()

    def note() -> str:
        effects.append('noted')
        return 'noted'

    code = "await note()\nawait shell(command='rm a')"
    agent = _scripted_agent(
        [Tool(note), _command_tool(started, name='shell')],
        [[ToolCallPart('run_code', {'code': code}, tool_call_id='cell-1')]],
        read,
    )
    row = await _stop_then_follow_up(tmp_path, agent, stop, [_approver(asked, stop)], code_mode=True)

    assert (effects, started, asked) == (['noted'], [], ['rm a'])
    assert row is None
    assert read == [UNKNOWN_OUTCOME_TOOL_RETURN]


async def test_call_that_asked_from_inside_its_body_keeps_unknown_outcome(tmp_path: Path) -> None:
    """A tool that acts and then raises `ApprovalRequired` waits in the same approvals as a call that never started.

    Not a VCR test: it exercises Pax's own history repair around a cancelled terminal turn.
    """
    effects: list[str] = []
    read: list[str] = []
    stop = anyio.Event()

    def publish() -> str:
        effects.append('uploaded')
        raise ApprovalRequired

    async def park(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        stop.set()
        await anyio.sleep_forever()
        return DeferredToolResults()  # pragma: no cover

    agent = _scripted_agent([Tool(publish)], [[ToolCallPart('publish', {}, tool_call_id='publish-1')]], read)
    row = await _stop_then_follow_up(tmp_path, agent, stop, [HandleDeferredToolCalls(park)], permissions='full')

    assert row is not None and row.requests.metadata == {}
    assert effects == ['uploaded']
    assert read == [UNKNOWN_OUTCOME_TOOL_RETURN]


@pytest.mark.parametrize('case', ['never-asked', 'not-saved', 'unreadable'])
async def test_call_without_a_saved_pause_keeps_unknown_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Without a saved pause Pax can read, a stopped call's outcome stays unknown.

    Not a VCR test: it injects database faults.
    """
    asked: list[str] = []
    read: list[str] = []
    stop = anyio.Event()
    real_get = PendingDeferredStore.get

    async def skip_save(*args: object, **kwargs: object) -> None:
        pass

    async def fail_once(self: PendingDeferredStore, conversation_id: str) -> PendingDeferred | None:
        monkeypatch.setattr(PendingDeferredStore, 'get', real_get)
        raise sqlite3.OperationalError('disk I/O error')

    if case == 'not-saved':
        monkeypatch.setattr(PendingDeferredStore, 'save', skip_save)
    never_asked = case == 'never-asked'
    agent = _scripted_agent([_command_tool([], stop if never_asked else None)], [[_call('rm a')]], read)
    shell_plugins = [_approver(asked, stop)]
    if case == 'unreadable':
        # Fail the read after the one the helper makes at the stop.
        async def read_then_fail(self: PendingDeferredStore, conversation_id: str) -> PendingDeferred | None:
            monkeypatch.setattr(PendingDeferredStore, 'get', fail_once)
            return await real_get(self, conversation_id)

        monkeypatch.setattr(PendingDeferredStore, 'get', read_then_fail)
    await _stop_then_follow_up(tmp_path, agent, stop, shell_plugins, permissions='full' if never_asked else 'auto')

    assert read == [UNKNOWN_OUTCOME_TOOL_RETURN]

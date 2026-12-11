"""Resuming a session interrupted while waiting on an approval or question re-asks and continues."""

import io
import json
import logging
import os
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
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    ValidatedToolArgs,
    WrapToolExecuteHandler,
)
from pydantic_ai.external_events import resolve_external_event
from pydantic_ai.messages import (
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
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage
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
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, PluginHost, TurnStart, load_plugin
from pydantic_ai_pax.runtime.pending_deferred import (
    PendingDeferredStore,
    pending_notice,
    unanswered_deferred_results,
)
from pydantic_ai_pax.runtime.permissions import UNANSWERED, approval_handler
from pydantic_ai_pax.runtime.process import ClaiProcess
from pydantic_ai_pax.runtime.session import Session, _GateAroundGroup, _PendingCheckpointGate, _would_flatten_group  # pyright: ignore[reportPrivateUsage]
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
) -> tuple[SessionRuntime[None, str], io.StringIO]:
    output = io.StringIO()
    process = ClaiProcess.open(SettingsStore(db_dir / 'config.db'))
    console = Console(file=output, force_terminal=False, width=200)
    shell = create_shell(
        agent,
        deps=None,
        plugins=plugins,
        usage_limits=None,
        console=console,
        settings=Settings(model=None, code_mode=False, session_namer=False),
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
            seen_returns.append(returns)  # pragma: no cover
            return ModelResponse(
                parts=[TextPart(f'read={returns.get("read_file")} cmd={returns["run_command"]}')]
            )  # pragma: no cover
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
        ran.append(command)  # pragma: no cover
        return f'ran {command}'  # pragma: no cover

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
    assert 'Pending approval will be re-asked.' in output.getvalue()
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
        # results settle it, so pin that here too — a surviving row would re-ask a call already denied.
        store = resumed.session.pending_deferred_store
        assert store is not None
        assert await store.get(conversation_id) is None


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

    asked_after: list[PermissionRequest] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        asked_after.append(held)  # pragma: no cover
        return PermissionDecision(approved=True)  # pragma: no cover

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
    assert asked_after == []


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
    assert 'be re-asked.' in output.getvalue()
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

    # A settled (cancelled) pause is not previewed as pending; the row stays `state='cancelled'` until cleared.
    # The saved summary can still read `running` when the turn save lost to a locked db, so settle the row on
    # the snapshot and preview with outcome `running` — there the `cancelled` guard, not the outcome, is what
    # suppresses the pending counts.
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
    # there the `cancelled` guard, not the outcome check, is what suppresses the pending counts.
    running_store = probe.session.pending_deferred_store
    assert running_store is not None
    assert await running_store.settle(conversation_id) is True
    previews.clear()
    assert await probe.sessions.command([]) == ''
    assert len(previews) == 1
    assert 'Pending approvals:' not in previews[0]
    await probe.close('exit')

    cancelled_resume, _ = _shell(workspace, db_dir, _removing_agent(ran), plugins=())
    await cancelled_resume.sessions.resume(conversation_id)
    assert cancelled_resume.session.pending_deferred is None
    # A settled row is flagged for deletion on the next turn-path clear instead of being restored.
    assert cancelled_resume.session._pending_checkpoint  # pyright: ignore[reportPrivateUsage]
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

    asked: list[PermissionRequest] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        asked.append(held)  # pragma: no cover
        return PermissionDecision(approved=True)  # pragma: no cover

    resumed, _ = _shell(workspace, tmp_path / 'stale_after', _removing_agent(ran), plugins=(approval_handler(approve),))
    await resumed.sessions.resume(conversation_id)
    assert resumed.session.pending_deferred is None
    assert resumed.session.messages[-1].state == 'interrupted'
    assert asked == []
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


async def test_late_clear_retries_delete_and_settle_under_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A lock on the post-turn checkpoint clear defers deletion to the next turn instead of failing it.

    Driven through the shell: cancelling the restored turn settles with a settle that loses to the lock
    (`False` in the cancel handler, then `None` on the next prompt's begin-turn clear), so the row stays
    pending behind both; that prompt's post-turn clear retries the settle, succeeds, and deletes the
    now-cancelled row. A late delete that loses to the lock likewise only logs and keeps the flag, and
    the same prompt's post-turn clear deletes the row once the lock is gone.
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

    asked: list[PermissionRequest] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        asked.append(held)  # pragma: no cover
        return PermissionDecision(approved=True)  # pragma: no cover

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
    real_settle = store.settle
    settle_attempts: list[str] = []

    async def locked_settle(target: str) -> bool | None:
        settle_attempts.append(target)
        if len(settle_attempts) == 1:
            return False
        if len(settle_attempts) == 2:
            return None
        return await real_settle(target)

    monkeypatch.setattr(store, 'settle', locked_settle)
    # Cancel the resumed turn: the cancel handler's settle loses to the lock (`False`), so the row stays
    # pending and the flag stays set. The queued prompt's begin-turn clear then loses again (`None`);
    # its post-turn clear retries the settle, succeeds, and deletes the now-cancelled row.
    async with anyio.create_task_group() as tg:
        tg.start_soon(resumed.run)
        await entered_before_run.wait()
        resumed.interrupts.cancel(exit_on_repeat=False)
        resumed.send_input('continue')
        resumed.send_input('/exit')
    await resumed.close('exit')
    assert len(settle_attempts) == 3
    assert await store.get(conversation_id) is None
    assert not resumed.session._pending_checkpoint  # pyright: ignore[reportPrivateUsage]
    # The cancelled call was never re-asked or run: the queued prompt only reports the interruption.
    assert asked == []
    assert ran == []

    # A late delete that loses to the lock only logs and keeps the flag; the post-turn clear retries it.
    settled_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'del_before', tmp_path / 'del_after', _removing_agent(ran)
    )
    entered2 = anyio.Event()

    class ParkBeforeRun2(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            entered2.set()
            await anyio.sleep_forever()

    settler, _ = _shell(workspace, tmp_path / 'del_after', _removing_agent(ran), plugins=(ParkBeforeRun2(),))
    await settler.sessions.resume(settled_id)
    async with anyio.create_task_group() as tg:
        tg.start_soon(settler.run)
        await entered2.wait()
        settler.interrupts.cancel(exit_on_repeat=False)
        settler.send_input('/exit')
    await settler.close('exit')
    settled_store = settler.session.pending_deferred_store
    assert settled_store is not None
    settled_row = await settled_store.get(settled_id)
    assert settled_row is not None and settled_row.cancelled

    asked2: list[PermissionRequest] = []

    async def approve2(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        asked2.append(held)  # pragma: no cover
        return PermissionDecision(approved=True)  # pragma: no cover

    deleter, _ = _shell(workspace, tmp_path / 'del_after', _removing_agent(ran), plugins=(approval_handler(approve2),))
    await deleter.sessions.resume(settled_id)
    assert deleter.session._pending_checkpoint  # pyright: ignore[reportPrivateUsage]
    deleter_store = deleter.session.pending_deferred_store
    assert deleter_store is not None
    real_delete = deleter_store.delete
    delete_attempts: list[str] = []

    async def locked_delete(target: str) -> None:
        delete_attempts.append(target)
        if len(delete_attempts) == 1:
            err = sqlite3.OperationalError('database is locked')
            err.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise err
        await real_delete(target)

    monkeypatch.setattr(deleter_store, 'delete', locked_delete)
    with caplog.at_level(logging.INFO, logger='pydantic_ai_pax.runtime.session'):
        deleter.send_input('continue')
        deleter.send_input('/exit')
        assert await deleter.run() == 'exit'
    assert 'Could not delete the answered pending pause yet' in caplog.text
    await deleter.close('exit')
    assert len(delete_attempts) == 2
    assert await deleter_store.get(settled_id) is None
    assert not deleter.session._pending_checkpoint  # pyright: ignore[reportPrivateUsage]
    assert asked2 == []
    assert ran == []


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
    deleter.session._pending_checkpoint = True  # pyright: ignore[reportPrivateUsage]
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
    assert pending_notice(DeferredToolRequests(approvals=[call_a])) == ' Pending approval will be re-asked.'
    assert pending_notice(DeferredToolRequests(approvals=[call_a, call_a2])) == ' Pending approvals will be re-asked.'
    assert pending_notice(DeferredToolRequests(calls=[call_q])) == ' Pending question will be re-asked.'
    assert pending_notice(DeferredToolRequests(calls=[call_q, call_q2])) == ' Pending questions will be re-asked.'
    assert (
        pending_notice(DeferredToolRequests(approvals=[call_a], calls=[call_q]))
        == ' Pending approvals and questions will be re-asked.'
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
    content_seen: list[object] = []

    def respond_with_content(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = {p.tool_name: p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)}
        if 'run_command' in returns:
            content_seen.extend(  # pragma: no cover
                p.content  # pragma: no cover
                for m in messages  # pragma: no cover
                for p in m.parts  # pragma: no cover
                if isinstance(p, UserPromptPart) and p.content != 'clean up'  # pragma: no cover
            )  # pragma: no cover
            return ModelResponse(parts=[TextPart('done')])  # pragma: no cover
        return ModelResponse(
            parts=[
                ToolCallPart('rich_read', {}, tool_call_id='rich-1'),
                ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='cmd-1'),
            ]
        )

    def rich_read() -> ToolReturn[str]:
        return ToolReturn(return_value='ok', content='extra attachment note')

    ran_rich: list[str] = []

    def run_cmd(command: str) -> str:
        ran_rich.append(command)  # pragma: no cover
        return 'ran'  # pragma: no cover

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
    probe, _ = _shell(workspace, tmp_path / 'ra', rich_agent)
    await probe.sessions.resume(rich_cid)
    assert probe.session.pending_deferred is None
    store = probe.session.pending_deferred_store
    assert store is not None
    assert await store.get(rich_cid) is None
    assert probe.session.messages[-1].state == 'interrupted'
    await probe.close('exit')
    assert ran_rich == []
    assert content_seen == []


async def test_private_sibling_prevents_checkpoint_and_is_not_reasked(tmp_path: Path) -> None:
    """A completed sibling in the paused batch with a `ui_visibility='private'` call prevents the checkpoint: the private call is never re-asked."""
    workspace = tmp_path / 'work'
    workspace.mkdir()
    reads: list[str] = []
    ran: list[str] = []
    seen_returns: dict[str, object] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = {
            part.tool_name: part.content for m in messages for part in m.parts if isinstance(part, ToolReturnPart)
        }
        if 'run_command' in returns:
            seen_returns.update(returns)  # pragma: no cover
            return ModelResponse(parts=[TextPart(f'done: {returns}')])  # pragma: no cover
        return ModelResponse(
            parts=[
                ToolCallPart('read_config', {}, tool_call_id='call-read'),
                ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='call-del'),
            ]
        )

    def read_config() -> str:
        reads.append('read')
        return 'cfg-ok'

    def run_command(command: str) -> str:
        ran.append(command)  # pragma: no cover
        return f'ran {command}'  # pragma: no cover

    def make_agent() -> Agent[None, str]:
        shell_tool = Tool(
            run_command,
            ui_visibility='private',
            metadata={'code_arg_name': 'command', 'code_arg_language': 'shell'},
        )
        return Agent(streamed(respond), deps_type=type(None), tools=[Tool(read_config), shell_tool])

    conversation_id = await _crash_while_waiting_approval(
        workspace, tmp_path / 'priv_before', tmp_path / 'priv_after', make_agent()
    )
    assert reads == ['read']
    assert ran == []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        return PermissionDecision(approved=True)  # pragma: no cover

    resumed, _ = _shell(workspace, tmp_path / 'priv_after', make_agent(), plugins=(approval_handler(approve),))
    await resumed.sessions.resume(conversation_id)
    # The config read completed before the pause in the same batch with a private sibling, so no
    # checkpoint is saved: resume falls back interrupted, the private call is never re-asked, and
    # nothing re-executes.
    assert resumed.session.pending_deferred is None
    store = resumed.session.pending_deferred_store
    assert store is not None
    assert await store.get(conversation_id) is None
    assert resumed.session.messages[-1].state == 'interrupted'
    await resumed.close('exit')
    assert reads == ['read']
    assert ran == []
    assert seen_returns == {}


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

    assert len(seen_model) == 1 and not isinstance(seen_model[0], TestModel)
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


async def test_cancelled_resume_before_deferred_event_keeps_pending_checkpoint(tmp_path: Path) -> None:
    """Cancelling a resumed `prompt(None)` before `DeferredToolRequestsEvent` settles the pause: restart never re-asks it."""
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

    # The early cancel settles (keeps) the row as cancelled rather than deleting it: a delete here would
    # be indistinguishable from a settle on the restart below, which falls back to interrupted either way.
    early_store = early_cancel.session.pending_deferred_store
    assert early_store is not None
    settled = await early_store.get(conversation_id)
    assert settled is not None and settled.cancelled

    asked: list[PermissionRequest] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:
        asked.append(held)  # pragma: no cover
        return PermissionDecision(approved=True)  # pragma: no cover

    restarted, output = _shell(
        workspace, tmp_path / 'early_after', _removing_agent(ran), plugins=(approval_handler(approve),)
    )
    restarted.send_input(f'/resume {conversation_id}')
    restarted.send_input('/exit')
    assert await restarted.run() == 'exit'
    await restarted.close('exit')

    assert asked == []
    assert ran == []
    assert f'Tool said: ran {COMMAND}' not in output.getvalue()


async def test_locked_gate_delete_blocks_executing_approved_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock error in the gate's pre-execution delete stops the approved call from running.

    The row is deleted by `_PendingCheckpointGate.wrap_tool_execute`, immediately before the
    approved call's handler runs; the lock error propagates out of that hook, so no call executes
    while its checkpoint row survives.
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
    # The gate's strict delete was blocked; the post-turn lenient clear retried and deleted the row,
    # so the checkpoint flag is cleared and no call ever executed.
    assert attempts == 2
    assert await store.get(conversation_id) is None
    assert not resumed.session._pending_checkpoint  # pyright: ignore[reportPrivateUsage]
    await resumed.close('exit')


async def test_cancel_after_tool_executes_keeps_gate_deleted_checkpoint_gone(tmp_path: Path) -> None:
    """Cancelling after the tool ran leaves the row already deleted by the gate before execution.

    The gate deletes the checkpoint strictly before the approved call executes, so the post-run
    cancel settles nothing: the row is gone because it was deleted pre-execution, not because the
    turn completed or a deferred-results event cleared it.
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
    # The gate deletes the row strictly before the approved call executes, so even though the
    # turn was cancelled after execution the checkpoint is already gone.
    assert await store.get(conversation_id) is None

    asked_again: list[PermissionRequest] = []

    async def approve_again(held: PermissionRequest) -> PermissionDecision:
        asked_again.append(held)  # pragma: no cover
        return PermissionDecision(approved=True)  # pragma: no cover

    restarted, _ = _shell(
        workspace, tmp_path / 'cancel_after', blocking_agent, plugins=(approval_handler(approve_again),)
    )
    await restarted.sessions.resume(conversation_id)
    assert restarted.session.pending_deferred is None
    assert asked_again == []
    assert ran == [COMMAND]


async def test_concurrent_restored_calls_share_one_checkpoint_delete() -> None:
    """Two restored calls executing concurrently share one checkpoint delete.

    Neither handler runs before the delete completes, and the delete runs once: concurrent callers
    serialize on the gate's lock, so a slow delete cannot let a second call slip past while the first
    is still deleting. This drives the gate directly because the shell path cannot hold a delete open
    across two concurrent restored calls or observe the single shared delete.
    """

    order: list[str] = []
    delete_started = anyio.Event()
    release_delete = anyio.Event()

    async def slow_delete() -> None:
        order.append('delete-start')
        delete_started.set()
        await release_delete.wait()
        order.append('delete-done')

    tool_def = ToolDefinition(name='remove_file', parameters_json_schema={'type': 'object', 'properties': {}})

    async def handler(args: ValidatedToolArgs) -> str:
        order.append('handler')
        return 'ok'

    gate = _PendingCheckpointGate[object](slow_delete, frozenset({'a'}))
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage())

    async def call_once() -> str:
        return await gate.wrap_tool_execute(
            ctx,
            call=ToolCallPart(tool_name='remove_file', tool_call_id='a', args={}),
            tool_def=tool_def,
            args={},
            handler=handler,
        )

    results: list[str] = []

    async def run_once() -> None:
        results.append(await call_once())

    async with anyio.create_task_group() as tg:
        tg.start_soon(run_once)
        tg.start_soon(run_once)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await delete_started.wait()
        assert order == ['delete-start']
        release_delete.set()
    assert results == ['ok', 'ok']
    assert order == ['delete-start', 'delete-done', 'handler', 'handler']


async def test_gate_delete_cancelled_while_waiting_cancels_delete_and_skips_handler() -> None:
    """Cancelling the caller inside the checkpoint delete cancels the delete and never runs the handler.

    Drives the gate directly because the shell path cancels whole turns, not one gated call
    mid-delete. A second caller still retries the delete afterwards, since the lock is released
    only by its holder and `_deleted` stays unset.
    """
    order: list[str] = []
    delete_started = anyio.Event()
    delete_cancelled = anyio.Event()
    allow_delete = anyio.Event()

    async def slow_delete() -> None:
        order.append('delete-start')
        delete_started.set()
        try:
            await allow_delete.wait()
        except BaseException:
            order.append('delete-cancelled')
            delete_cancelled.set()
            raise
        order.append('delete-done')

    async def handler(args: ValidatedToolArgs) -> str:
        order.append('handler')
        return 'ok'

    gate = _PendingCheckpointGate[object](slow_delete, frozenset({'a'}))
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage())
    tool_def = ToolDefinition(name='remove_file', parameters_json_schema={'type': 'object', 'properties': {}})

    async def call_once() -> str:
        return await gate.wrap_tool_execute(
            ctx,
            call=ToolCallPart(tool_name='remove_file', tool_call_id='a', args={}),
            tool_def=tool_def,
            args={},
            handler=handler,
        )

    async with anyio.create_task_group() as tg:
        tg.start_soon(call_once)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await delete_started.wait()
        tg.cancel_scope.cancel()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await delete_cancelled.wait()
    assert order == ['delete-start', 'delete-cancelled']

    # The cancelled caller released the lock and left the gate armed, so a later call retries the
    # delete instead of running its handler against a surviving row.
    allow_delete.set()
    assert await call_once() == 'ok'
    assert order == ['delete-start', 'delete-cancelled', 'delete-start', 'delete-done', 'handler']


async def test_gate_around_group_runs_wrapped_hooks_after_delete() -> None:
    """A sole-group wrap runs the group's execution hooks after the checkpoint delete.

    Regression: bypassing `wrapped.wrap_tool_execute` skipped ToolBudgets enforcement on resume.
    This drives the composition directly because the shell path cannot observe the delete landing
    before the wrapped group's hooks.
    """

    order: list[str] = []

    async def delete() -> None:
        order.append('delete')

    class _Group(AbstractCapability[object]):
        async def wrap_tool_execute(
            self,
            ctx: RunContext[object],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: ValidatedToolArgs,
            handler: WrapToolExecuteHandler,
        ) -> str:
            order.append('group-before')
            result = await handler(args)
            order.append('group-after')
            return result

    async def handler(args: ValidatedToolArgs) -> str:
        order.append('handler')
        return 'ok'

    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage())
    call = ToolCallPart(tool_name='remove_file', tool_call_id='a', args={})
    tool_def = ToolDefinition(name='remove_file', parameters_json_schema={'type': 'object', 'properties': {}})
    gate = _PendingCheckpointGate[object](delete, frozenset({'a'}))
    around = _GateAroundGroup[object](gate=gate, wrapped=_Group())
    assert await around.wrap_tool_execute(ctx, call=call, tool_def=tool_def, args={}, handler=handler) == 'ok'
    assert order == ['delete', 'group-before', 'handler', 'group-after']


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
    assert 'Pending approval will be re-asked.' not in output.getvalue()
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
    assert probe.session._pending_checkpoint  # pyright: ignore[reportPrivateUsage]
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
    with caplog.at_level(logging.INFO, logger='pydantic_ai_pax.runtime.session'):
        await probe.session.commit_messages([ModelRequest(parts=[UserPromptPart('continued')])])
    assert 'Could not delete the answered pending pause yet' in caplog.text
    assert probe.session._pending_checkpoint  # pyright: ignore[reportPrivateUsage]
    assert await store.get(conversation_id) is not None
    monkeypatch.setattr(store, 'delete', disk_delete)
    with pytest.raises(sqlite3.OperationalError, match='disk I/O'):
        await probe.session.commit_messages([ModelRequest(parts=[UserPromptPart('continued')])])
    monkeypatch.setattr(store, 'delete', real_delete)
    await probe.session.commit_messages([ModelRequest(parts=[UserPromptPart('continued')])])
    assert await store.get(conversation_id) is None
    await probe.close('exit')


async def test_gate_wraps_sole_combined_group_instead_of_prepending(tmp_path: Path) -> None:
    """A sole non-deferred `CombinedCapability` subclass is wrapped by the gate, not flattened (#16708).

    Drives `_gate_restored_calls` directly because the run-level capability composition a prompt
    builds is not observable from outside the run.
    """
    workspace = tmp_path / 'work'
    workspace.mkdir()
    ran: list[str] = []
    shell, _ = _shell(workspace, tmp_path / 'group_after', _removing_agent(ran))
    session: Session[None, str] = shell.session
    assert session.pending_deferred_store is not None
    session._pending_checkpoint = True  # pyright: ignore[reportPrivateUsage]
    pending = DeferredToolRequests(approvals=[ToolCallPart('run_command', {'command': COMMAND}, tool_call_id='cmd-1')])

    class SoleGroup(CombinedCapability[None]):
        pass

    sole = SoleGroup(())
    assert _would_flatten_group([sole])
    assert not _would_flatten_group([CombinedCapability[None](())])
    assert not _would_flatten_group([sole, sole])
    gated = session._gate_restored_calls([sole], pending)  # pyright: ignore[reportPrivateUsage]
    assert len(gated) == 1
    assert isinstance(gated[0], _GateAroundGroup)
    await shell.close('exit')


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

    asked_after: list[PermissionRequest] = []

    async def approve(held: PermissionRequest) -> PermissionDecision:  # pragma: no cover
        asked_after.append(held)  # pragma: no cover
        return PermissionDecision(approved=True)  # pragma: no cover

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

    assert asked_after == []
    assert resumed.session.pending_deferred is not None
    assert 'Choose a model first' not in output.getvalue()

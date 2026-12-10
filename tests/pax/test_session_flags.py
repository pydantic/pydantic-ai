"""`--session-id` and `--fork-session` name a new conversation or continue in a copy, as Claude Code's do."""

import asyncio
import os
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import ClassVar
from uuid import UUID

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, SqliteSessionStore
from pydantic_ai_pax import chat
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.cli import cli, headless, web
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import ConversationDeleted, Plugin, SessionStart
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.sessions import Sessions
from pydantic_ai_pax.ui.menus.session_browser import SessionBrowser

NEW_ID = '0b4f5d8e-3c1a-4e6b-9f2d-7a8c9b0d1e2f'
OTHER_ID = '6f1c2b3a-4d5e-4f60-8a7b-9c0d1e2f3a4b'
THIRD_ID = '7d2e3f4a-5b6c-4d7e-8f90-a1b2c3d4e5f6'


def session_in(tmp_path: Path) -> Session[None, str]:
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    return Session(Agent(TestModel()), deps=None, conversations=store, workspace=tmp_path)


async def test_clear_names_the_new_conversation(tmp_path: Path) -> None:
    session = session_in(tmp_path)
    await session.prompt('first')
    await session.clear(NEW_ID)
    assert session.conversation_id == NEW_ID
    await session.prompt('second')
    assert session.conversations is not None
    assert (await session.conversations.get(conversation_id=NEW_ID)).summary.title == 'second'
    with pytest.raises(ValueError, match=f'A saved session already uses the ID {NEW_ID}.'):
        await session.clear(NEW_ID)
    assert session.conversation_id == NEW_ID

    unsaved = Session(Agent(TestModel()), deps=None)
    await unsaved.clear(NEW_ID)
    assert unsaved.conversation_id == NEW_ID


async def test_fork_copies_and_leaves_the_original(tmp_path: Path) -> None:
    session = session_in(tmp_path)
    store = session.conversations
    assert store is not None
    await session.prompt('original work')
    original = session.summary
    forked = await session.fork(NEW_ID)
    assert forked.id == NEW_ID
    assert session.conversation_id == NEW_ID
    assert session.title == 'original work'
    await session.prompt('only in the copy')
    copy = await store.get(conversation_id=NEW_ID)
    source = await store.get(conversation_id=original.id)
    assert copy.messages[: len(source.messages)] == source.messages
    assert len(copy.messages) > len(source.messages)
    assert source.summary.revision == original.revision

    assert UUID((await session.fork()).id)
    with pytest.raises(ValueError, match='already uses the ID'):
        await session.fork(original.id)
    with pytest.raises(ValueError, match='not configured'):
        await Session(Agent(TestModel()), deps=None).fork()


async def test_fork_refuses_a_running_conversation(tmp_path: Path) -> None:
    started = anyio.Event()
    release = anyio.Event()
    agent = Agent(TestModel())

    @agent.tool_plain
    async def wait() -> str:
        started.set()
        await release.wait()
        return 'ok'

    session = Session(
        agent,
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(session.prompt, 'go')
        await started.wait()
        with pytest.raises(RuntimeError, match='Cannot fork a running conversation'):
            await session.fork()
        release.set()


async def test_launch_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = session_in(tmp_path)
    store = session.conversations
    assert store is not None
    context = CommandContext(
        settings=Settings(model=None, session_namer=False),
        store=SettingsStore(tmp_path / 'config.db'),
        apply_setting=lambda key, settings: None,
    )
    service = Sessions(session=session, store=store, context=context)
    await session.prompt('saved work')
    saved = session.conversation_id
    await session.clear()

    assert not service.chosen
    assert await service.start(resume=saved, session_id=NEW_ID, fork=True) == ''
    assert session.conversation_id == NEW_ID
    assert service.chosen
    # Only while the shell holds that conversation: a plugin loaded after `/new` was not given one.
    await session.clear()
    assert not service.chosen
    await session.resume(NEW_ID)
    assert service.chosen

    def cancel(browser: SessionBrowser) -> str:
        return ''

    monkeypatch.setattr(SessionBrowser, 'run', cancel)
    assert await service.start(resume='', session_id=OTHER_ID, fork=True) == ''
    assert (session.conversation_id, session.messages) == (OTHER_ID, [])
    assert await service.start(resume=saved) == ''
    assert session.conversation_id == saved

    # The Python API refuses what the CLI refuses, before changing the conversation.
    with pytest.raises(ValueError, match=r'can only be combined with `resume` \(`--resume`\) when `fork_session`'):
        await service.start(resume=saved, session_id=THIRD_ID)
    with pytest.raises(ValueError, match=r'`fork_session` \(`--fork-session`\) requires `resume` \(`--resume`\)'):
        await service.start(resume=None, fork=True)
    with pytest.raises(ValueError, match="'not-a-uuid' is not a valid UUID"):
        await service.start(resume=None, session_id='not-a-uuid')
    assert session.conversation_id == saved
    # A UUID in another case is saved as Pax writes UUIDs.
    await service.start(resume=None, session_id=THIRD_ID.upper())
    assert session.conversation_id == THIRD_ID


async def test_headless_refuses_the_browser(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r'explicit `resume` \(`--resume SESSION-ID`\)'):
        await headless.run_headless(
            text='go',
            settings=Settings(model=None),
            store=SettingsStore(tmp_path / 'config.db'),
            project=ProjectSettings(),
            resume='',
        )


async def test_chat_checks_launch_options_before_drawing(tmp_path: Path) -> None:
    output = StringIO()
    with pytest.raises(ValueError, match=r'`fork_session` \(`--fork-session`\) requires `resume` \(`--resume`\)'):
        await chat(
            Agent(TestModel()),
            deps=None,
            console=Console(file=output),
            store=SettingsStore(tmp_path / 'settings.db'),
            fork_session=True,
        )
    assert output.getvalue() == ''


class Launched(Plugin):
    """Records the conversation it starts on, and whether the launch options chose it."""

    seen: ClassVar[list[tuple[str, str | None, bool]]] = []

    async def on_session_start(self, event: SessionStart) -> None:
        conversation = self.host.conversation
        self.seen.append((conversation.conversation_id, conversation.title, event.conversation_chosen))


async def test_chat_applies_launch_options_before_plugins(tmp_path: Path) -> None:
    saved = Session(Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'))
    await saved.prompt('earlier work')
    Launched.seen.clear()
    launches: list[tuple[str | None, str | None]] = [(None, NEW_ID), (saved.conversation_id, None), (None, None)]
    for resume, session_id in launches:
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            pipe.send_text('/exit\n')
            await chat(
                Agent(TestModel()),
                deps=None,
                console=Console(file=StringIO()),
                store=SettingsStore(tmp_path / 'settings.db'),
                builtin_plugins=[PluginSettings(id='launched', factory='tests.pax.test_session_flags:Launched')],
                resume=resume,
                session_id=session_id,
                fork_session=resume is not None,
            )
    [new, fork, plain] = Launched.seen
    assert new == (NEW_ID, None, True)
    assert fork[0] not in (NEW_ID, saved.conversation_id) and fork[1:] == ('earlier work', True)
    assert plain[1:] == (None, False)


async def test_browser_selection_forks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = session_in(tmp_path)
    store = session.conversations
    assert store is not None
    service = Sessions(
        session=session,
        store=store,
        context=CommandContext(
            settings=Settings(model=None, session_namer=False),
            store=SettingsStore(tmp_path / 'config.db'),
            apply_setting=lambda key, settings: None,
        ),
    )
    await session.prompt('saved work')
    saved = session.conversation_id
    await session.clear()

    def pick(browser: SessionBrowser) -> str:
        return saved

    monkeypatch.setattr(SessionBrowser, 'run', pick)
    assert await service.start(resume='', session_id=NEW_ID, fork=True) == ''
    assert (session.conversation_id, service.chosen) == (NEW_ID, True)
    copy = await store.get(conversation_id=NEW_ID)
    original = await store.get(conversation_id=saved)
    assert copy.messages == original.messages and copy.messages


async def test_headless_session_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(TestModel(call_tools=[])))
    result = await headless.run_headless(
        text='go',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        session_id=NEW_ID,
    )
    assert result == 0
    saved = await SqliteSessionStore(database=tmp_path / 'sessions.db').get(conversation_id=NEW_ID)
    assert saved.summary.title == 'go' and saved.messages


async def test_deferred_startup_claim_fires_once(tmp_path: Path) -> None:
    """`Sessions.start(defer_notify=True)` holds `ConversationDeleted(reason='reused')` until `finish_start()`."""
    store = SettingsStore(tmp_path / 'config.db')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO()),
        settings=Settings(model=None, session_namer=False),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=True,
    )
    seen: list[ConversationDeleted] = []

    async def record(event: ConversationDeleted) -> None:
        seen.append(event)

    shell.session.on_delete = record
    try:
        # Deferred startup claim: silent before plugins load, then fires once in `finish_start()`.
        await shell.sessions.start(resume=None, session_id=NEW_ID, defer_notify=True)
        assert seen == []
        await shell.sessions.finish_start()
        assert seen == [ConversationDeleted(conversation_id=NEW_ID, reason='reused')]
        await shell.sessions.finish_start()
        assert len(seen) == 1

        # Non-deferred claim (as after startup plugins load): fires immediately and leaves nothing for `finish_start()`.
        seen.clear()
        await shell.sessions.start(resume=None, session_id=OTHER_ID)
        assert seen == [ConversationDeleted(conversation_id=OTHER_ID, reason='reused')]
        await shell.sessions.finish_start()
        assert len(seen) == 1
    finally:
        await shell.close('exit')


async def test_browser_restore_of_current_session_is_chosen_without_a_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = session_in(tmp_path)
    await session.prompt('saved work')
    assert session.conversations is not None
    service = Sessions(
        session=session,
        store=session.conversations,
        context=CommandContext(
            settings=Settings(model=None, session_namer=False),
            store=SettingsStore(tmp_path / 'config.db'),
            apply_setting=lambda key, settings: None,
        ),
    )

    def pick(browser: SessionBrowser) -> str:
        return session.conversation_id

    monkeypatch.setattr(SessionBrowser, 'run', pick)
    assert await service.start(resume='') == ''
    assert service.chosen


@pytest.mark.parametrize('has_history', [False, True])
async def test_fork_of_interrupted_session_is_silent(tmp_path: Path, has_history: bool) -> None:
    session = session_in(tmp_path)
    store = session.conversations
    assert store is not None
    if has_history:
        await session.prompt('earlier work')
    interrupted = await store.save(summary=replace(session.summary, outcome='failed'), messages=session.messages)
    context = CommandContext(
        settings=Settings(model=None, session_namer=False),
        store=SettingsStore(tmp_path / 'config.db'),
        apply_setting=lambda key, settings: None,
    )
    original = await store.get(conversation_id=interrupted.id)
    restored = session_in(tmp_path)
    with capture_run_messages() as requests:
        notice = await Sessions(session=restored, store=store, context=context).start(resume=interrupted.id, fork=True)
    expected: list[ModelMessage] = (
        [*original.messages[:-1], replace(original.messages[-1], state='interrupted')] if has_history else []
    )
    assert requests == []
    assert notice == ''
    assert restored.conversation_id != interrupted.id
    assert restored.messages == expected
    assert (await store.get(conversation_id=restored.conversation_id)).messages == expected
    assert await store.get(conversation_id=interrupted.id) == original
    assert len(await store.listing()) == 2


async def test_headless_fork(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    saved = Session(Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'))
    await saved.prompt('earlier work')
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(TestModel(call_tools=[])))
    result = await headless.run_headless(
        text='continue',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        resume=saved.conversation_id,
        session_id=NEW_ID,
        fork_session=True,
    )
    assert result == 0
    assert saved.conversations is not None
    copy = await saved.conversations.get(conversation_id=NEW_ID)
    original = await saved.conversations.get(conversation_id=saved.conversation_id)
    assert len(copy.messages) > len(original.messages) == len(saved.messages)


async def test_headless_resume_after_failed_turn_keeps_stderr_free_of_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    saved = Session(Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'))
    await saved.prompt('earlier work')
    store = saved.conversations
    assert store is not None
    # The turn never finished, as a crashed or killed run leaves it.
    await store.save(summary=replace(saved.summary, outcome='failed'), messages=saved.messages)
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(TestModel(call_tools=[])))
    result = await headless.run_headless(
        text='go',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        resume=saved.conversation_id,
    )
    assert result == 0
    continued = await store.get(conversation_id=saved.conversation_id)
    assert continued.messages[: len(saved.messages)] == [
        *saved.messages[:-1],
        replace(saved.messages[-1], state='interrupted'),
    ]
    assert len(continued.messages) > len(saved.messages)
    captured = capsys.readouterr()
    assert 'Resumed' not in captured.err and 'Forked' not in captured.err
    assert 'Interrupted session' not in captured.err and 'No tools were replayed' not in captured.err
    assert 'success' in captured.out
    assert 'Interrupted session' not in captured.out


async def test_headless_fork_of_interrupted_session_keeps_stderr_free_of_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    saved = Session(Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'))
    await saved.prompt('earlier work')
    store = saved.conversations
    assert store is not None
    await store.save(summary=replace(saved.summary, outcome='failed'), messages=saved.messages)
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(TestModel(call_tools=[])))
    result = await headless.run_headless(
        text='go',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        resume=saved.conversation_id,
        session_id=NEW_ID,
        fork_session=True,
    )
    assert result == 0
    forked = await store.get(conversation_id=NEW_ID)
    assert forked.messages[: len(saved.messages)] == [
        *saved.messages[:-1],
        replace(saved.messages[-1], state='interrupted'),
    ]
    assert len(forked.messages) > len(saved.messages)
    assert (await store.get(conversation_id=saved.conversation_id)).messages == saved.messages
    captured = capsys.readouterr()
    assert 'Resumed' not in captured.err and 'Forked' not in captured.err
    assert 'Interrupted session' not in captured.err and 'No tools were replayed' not in captured.err
    assert 'success' in captured.out
    assert 'Interrupted session' not in captured.out


async def test_headless_ordinary_resume_keeps_stderr_free_of_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    saved = Session(Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'))
    await saved.prompt('earlier work')
    store = saved.conversations
    assert store is not None
    # A title can carry the words a warning uses.
    await store.save(summary=replace(saved.summary, title='Use SQLite instead of JSON'), messages=saved.messages)
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(TestModel(call_tools=[])))
    result = await headless.run_headless(
        text='go',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        resume=saved.conversation_id,
    )
    assert result == 0
    continued = await store.get(conversation_id=saved.conversation_id)
    assert continued.messages[: len(saved.messages)] == saved.messages
    assert len(continued.messages) > len(saved.messages)
    captured = capsys.readouterr()
    assert 'success' in captured.out
    assert 'Resumed' not in captured.out
    assert 'Resumed' not in captured.err


async def test_headless_resume_of_busy_session_is_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    saved = Session(Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'))
    await saved.prompt('first')
    store = saved.conversations
    assert store is not None
    # This process is alive, so the session is busy in it, as in test_sessions.py.
    await store.save(summary=replace(saved.summary, outcome='running', owner_pid=os.getpid()), messages=saved.messages)
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(TestModel(call_tools=[])))
    result = await headless.run_headless(
        text='continue',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        resume=saved.conversation_id,
    )
    assert result == 0
    summaries = await store.listing()
    assert len(summaries) == 2
    forked_id = next(summary.id for summary in summaries if summary.id != saved.conversation_id)
    forked = await store.get(conversation_id=forked_id)
    assert forked.messages[: len(saved.messages)] == [
        *saved.messages[:-1],
        replace(saved.messages[-1], state='interrupted'),
    ]
    assert len(forked.messages) > len(saved.messages)
    assert (await store.get(conversation_id=saved.conversation_id)).messages == saved.messages
    captured = capsys.readouterr()
    assert 'Session is busy' not in captured.err
    assert 'Resumed' not in captured.err and 'Forked' not in captured.err
    assert 'Interrupted session' not in captured.err and 'No tools were replayed' not in captured.err
    assert 'success' in captured.out
    assert 'Resumed a fork of it instead' not in captured.out


async def test_headless_resume_of_busy_session_with_a_fork_is_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    database = tmp_path / 'sessions.db'
    saved = Session(Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=database))
    await saved.prompt('first')
    store = saved.conversations
    assert store is not None
    head = await store.save(
        summary=replace(saved.summary, outcome='running', run_id='live', owner_pid=os.getpid()), messages=saved.messages
    )
    # An earlier resume of the busy session saved a fork, which this resume continues, as in test_sessions.py.
    forked = Session(Agent(TestModel()), deps=None, conversations=SqliteSessionStore(database=database))
    await forked.resume(head.id)
    await forked.prompt('continue in the fork')
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(TestModel(call_tools=[])))
    result = await headless.run_headless(
        text='continue',
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
        resume=head.id,
    )
    assert result == 0
    continued = await store.get(conversation_id=forked.conversation_id)
    assert continued.messages[: len(forked.messages)] == forked.messages
    assert len(continued.messages) > len(forked.messages)
    assert len(await store.listing()) == 2
    assert (await store.get(conversation_id=saved.conversation_id)).messages == saved.messages
    captured = capsys.readouterr()
    assert 'Resumed' not in captured.err and 'Forked' not in captured.err
    assert 'Interrupted session' not in captured.err and 'No tools were replayed' not in captured.err
    assert 'success' in captured.out
    assert 'Resumed its existing fork instead' not in captured.out


@pytest.mark.parametrize(
    'args',
    [
        ['--session-id', 'not-a-uuid'],
        ['--fork-session'],
        ['--resume', 'x', '--session-id', NEW_ID],
        ['--session-id', NEW_ID, 'config'],
        ['--fork-session', 'plugins'],
        ['-c', '--resume', 'x'],
        ['--continue', 'config'],
        ['-c', '--worktree'],
        ['-c', '--session-id', NEW_ID],
    ],
)
def test_invalid_flag_combinations(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    monkeypatch.setattr('sys.argv', ['pax', *args])
    with pytest.raises(SystemExit) as error:
        cli.run()
    assert error.value.code == 2


@pytest.mark.parametrize('prompt', [False, True])
def test_flags_reach_the_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt: bool) -> None:
    argv = ['--database', str(tmp_path / 'config.db'), '--resume', 'x', '--fork-session']
    monkeypatch.setattr('sys.argv', ['pax', *argv, '--session-id', NEW_ID.upper(), *(['-p', 'hi'] if prompt else [])])
    seen: list[tuple[str | None, bool]] = []

    async def launch(*, session_id: str | None, fork_session: bool, **_: object) -> int:
        seen.append((session_id, fork_session))
        return 0

    async def chat(*args: object, session_id: str | None, fork_session: bool, **_: object) -> None:
        await launch(session_id=session_id, fork_session=fork_session)

    monkeypatch.setattr(headless, 'run_headless', launch)
    monkeypatch.setattr('pydantic_ai_pax.app.chat', chat)
    if prompt:
        with pytest.raises(SystemExit):
            cli.run()
    else:
        cli.run()
    assert seen == [(NEW_ID, True)]


@pytest.mark.parametrize('mode', [[], ['-p', 'hi'], ['--web']])
def test_continue_resumes_the_newest_session_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: list[str]
) -> None:
    """`--continue` restores this directory's newest unarchived session, whichever way Pax runs, or starts fresh."""
    here, other, empty = tmp_path / 'here', tmp_path / 'other', tmp_path / 'empty'
    for directory in (here, other, empty):
        directory.mkdir()
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')

    async def save(workspace: Path, *, archived: bool = False) -> str:
        summary = await store.save(summary=ConversationSummary(workspace=str(workspace.resolve())), messages=[])
        if archived:
            await store.set_archived(conversation_id=summary.id, archived=True)
        return summary.id

    async def save_all() -> str:
        await save(here)
        newest_here = await save(here)
        await save(other)
        await save(here, archived=True)
        return newest_here

    newest_here = asyncio.run(save_all())
    seen: list[tuple[str | None, str | None, bool]] = []

    async def launch(*, resume: str | None, session_id: str | None, fork_session: bool, **_: object) -> int:
        seen.append((resume, session_id, fork_session))
        return 0

    async def chat(*args: object, resume: str | None, session_id: str | None, fork_session: bool, **_: object) -> None:
        await launch(resume=resume, session_id=session_id, fork_session=fork_session)

    monkeypatch.setattr(headless, 'run_headless', launch)
    monkeypatch.setattr(web, 'run_web', launch)
    monkeypatch.setattr('pydantic_ai_pax.app.chat', chat)
    for directory in (here, empty):
        monkeypatch.chdir(directory)
        monkeypatch.setattr(
            'sys.argv',
            ['pax', '--database', str(tmp_path / 'config.db'), '-c', '--fork-session', '--session-id', NEW_ID, *mode],
        )
        try:
            cli.run()
        except SystemExit as exit:
            assert exit.code == 0
    # With none saved here, there is nothing to copy: the new session is not a fork, and takes the given ID.
    assert seen == [(newest_here, NEW_ID, True), (None, NEW_ID, False)]
    assert capsys.readouterr().err == f'No saved session in {empty}; starting a new one.\n'

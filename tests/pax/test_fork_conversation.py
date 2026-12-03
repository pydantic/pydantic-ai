"""Interactive `/fork`: branch the current session from a chosen turn into an independent saved session."""

from datetime import UTC, datetime, timedelta
from functools import partial
from io import StringIO
from pathlib import Path

import anyio
import pytest
from rich.console import Console
from rich.text import Text
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent
from pydantic_ai.messages import (
    CompactionPart,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import SummarizingCompaction, compact_now
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_harness.sub_agents import DelegationTask
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import ConversationChanged, ConversationDeleted
from pydantic_ai_pax.runtime.rewind import ForkPoint, fork_points
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus.fork import build_fork_menu, fork_conversation
from pydantic_ai_pax.ui.menus.menu_worker import without_terminal
from tests.pax.menu_script import Script, pick
from tests.pax.test_sessions import saved_session

EXPLICIT_ID = '1c5f6a2e-9d0b-4c8e-a132-7b4d9e8f0a12'


def _shell(tmp_path: Path, output: StringIO):
    return create_shell(
        Agent(TestModel(custom_output_text='reply')),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=160),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        headless=True,
    )


def test_fork_points_boundaries_and_non_prompt_messages() -> None:
    assert fork_points([]) == []

    report = DelegationTask(
        id='a' * 32, agent_name='worker', prompt='p', conversation_id='c', status='finished', outcome='ok'
    )
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('system')]),
        ModelRequest(parts=[UserPromptPart('first')], run_id='r1'),
        ModelResponse(parts=[ToolCallPart('tool', {}, 'call-1')], run_id='r1'),
        ModelRequest(parts=[ToolReturnPart('tool', 'ok', 'call-1'), UserPromptPart('steer')], run_id='r1'),
        ModelRequest(parts=[UserPromptPart('more steering')], run_id='r1'),
        ModelResponse(parts=[TextPart('done 1')], run_id='r1'),
        ModelRequest(parts=[report.report()], run_id='report'),
        ModelResponse(parts=[TextPart('reviewed')], run_id='report'),
        ModelRequest(
            parts=[RetryFeedbackPart('retry', retry=RetryInfo(cause='model_retry')), UserPromptPart('not a boundary')]
        ),
        ModelRequest(parts=[UserPromptPart([ImageUrl('https://example.com/a.png')])], run_id='r2'),
        ModelResponse(parts=[ToolCallPart('only_tool', {}, 'call-2')], run_id='r2'),
        ModelRequest(parts=[UserPromptPart('third')], run_id='r3'),
        ModelResponse(parts=[TextPart('answer 3')], run_id='r3'),
    ]
    assert fork_points(messages) == [
        ForkPoint(turn=1, message_count=9, prompt='first', response='reviewed', current=False, reason=''),
        ForkPoint(turn=2, message_count=11, prompt='', response='', current=False, reason=''),
        ForkPoint(turn=3, message_count=13, prompt='third', response='answer 3', current=True, reason=''),
    ]


async def test_fork_points_respect_compaction_guard() -> None:
    session = Session(Agent(TestModel(custom_output_text='reply')), deps=None)
    for text in ('first', 'second', 'third'):
        await session.prompt(text)

    # Compact keeping two turns: second/third predate compaction, so cutting before third is disabled.
    compacted = await compact_now(
        SummarizingCompaction(max_messages=1, keep_messages=4, preserve_first_user_message=False),
        session.messages,
        model=TestModel(custom_output_text='summary of turn 1'),
    )
    # Right after compaction, the full current conversation is still forkable while the inner cut is disabled.
    assert [(p.turn, p.prompt, p.current, p.reason) for p in fork_points(compacted)] == [
        (1, 'second', False, 'predates rewritten context'),
        (2, 'third', True, ''),
    ]
    compacted_menu = build_fork_menu(compacted)
    assert [item.label for item in compacted_menu._items] == [  # pyright: ignore[reportPrivateUsage]
        '2. third (current)',
        '1. second (predates rewritten context)',
    ]

    continued = Session(Agent(TestModel(custom_output_text='after reply')), deps=None, message_history=compacted)
    await continued.prompt('after compaction')
    # Cutting after `third` (right before `after compaction`) is safe because `after compaction` postdates compaction.
    assert [(p.turn, p.prompt, p.message_count, p.current, p.reason) for p in fork_points(continued.messages)] == [
        (1, 'second', 2, False, 'predates rewritten context'),
        (2, 'third', 4, False, ''),
        (3, 'after compaction', 6, True, ''),
    ]


def test_fork_points_without_leading_user_prompt() -> None:
    earlier = datetime(2026, 10, 21, 12, 0, tzinfo=UTC)
    compacted_at = earlier + timedelta(minutes=5)
    later = compacted_at + timedelta(minutes=1)

    only_compacted: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content='summary')], timestamp=compacted_at),
        ModelResponse(parts=[TextPart('last answer')]),
    ]
    assert fork_points(only_compacted) == [
        ForkPoint(turn=0, message_count=2, prompt='', response='last answer', current=True, reason=''),
    ]

    with_followup: list[ModelMessage] = [
        *only_compacted,
        ModelRequest(parts=[UserPromptPart('next', timestamp=later)], run_id='r2'),
        ModelResponse(parts=[TextPart('next answer')], run_id='r2'),
    ]
    assert fork_points(with_followup) == [
        ForkPoint(turn=0, message_count=2, prompt='', response='last answer', current=False, reason=''),
        ForkPoint(turn=1, message_count=4, prompt='next', response='next answer', current=True, reason=''),
    ]

    # Earlier history whose first prompt predates a newer unowned system prompt is disabled.
    prior_disabled: list[ModelMessage] = [
        ModelResponse(parts=[TextPart('earlier reply')]),
        ModelRequest(parts=[UserPromptPart('old prompt', timestamp=earlier)], run_id='r1'),
        ModelRequest(parts=[SystemPromptPart('rewritten', timestamp=compacted_at)]),
    ]
    assert fork_points(prior_disabled) == [
        ForkPoint(
            turn=0,
            message_count=1,
            prompt='',
            response='earlier reply',
            current=False,
            reason='predates rewritten context',
        ),
        ForkPoint(turn=1, message_count=3, prompt='old prompt', response='', current=True, reason=''),
    ]


@pytest.mark.parametrize('key', ['enter', 'escape', 'ctrl-c'])
def test_build_fork_menu_selects_and_sanitizes_preview(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    long_prompt = 'first ' + ('word ' * 100) + '\x1b]52;c;payload\x07'
    long_response = 'resp ' + ('detail ' * 100) + '\x1b]52;c;secret\x07'
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(long_prompt)], run_id='r1'),
        ModelResponse(parts=[TextPart(long_response)], run_id='r1'),
        ModelRequest(parts=[UserPromptPart('second')], run_id='r2'),
        ModelResponse(parts=[TextPart('reply two')], run_id='r2'),
    ]
    output = StringIO()
    monkeypatch.setattr('sys.stdout', output)
    keys = iter(['down', key])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.fork.menu_key', lambda: next(keys))
    result = build_fork_menu(messages).run()
    if key == 'enter':
        assert result.item is not None
        assert result.item.value == ForkPoint(
            turn=1, message_count=2, prompt=long_prompt, response=long_response, current=False
        )
    else:
        assert result.cancelled
    text = ' '.join(Text.from_ansi(output.getvalue().replace('\r\n', '\n')).plain.split())
    assert 'Fork conversation' in text
    assert '/ search - Enter fork - Esc cancel' in text
    assert 'after turn 1' in text and '2 of 4 messages' in text
    assert 'Files and tool side effects' in text and 'are NOT undone.' in text
    assert '...' in text
    assert '\x1b]52;' not in output.getvalue() and '\x07' not in output.getvalue()


def test_build_fork_menu_supports_slash_search_and_special_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    # Empty menu cancels cleanly.
    output = StringIO()
    monkeypatch.setattr('sys.stdout', output)
    keys = iter(['enter', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.fork.menu_key', lambda: next(keys))
    assert build_fork_menu([]).run().cancelled
    assert 'No turns to fork yet.' in output.getvalue()

    # Slash-to-search filters by turn prompt and picks the match on Enter.
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('design database schema')], run_id='r1'),
        ModelResponse(parts=[TextPart('schema ready')], run_id='r1'),
        ModelRequest(parts=[UserPromptPart('add OAuth login')], run_id='r2'),
        ModelResponse(parts=[TextPart('oauth ready')], run_id='r2'),
    ]
    monkeypatch.setattr('sys.stdout', StringIO())
    search_keys = iter(['/', 'd', 'a', 't', 'a', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.fork.menu_key', lambda: next(search_keys))
    picked = build_fork_menu(messages).run()
    assert picked.item is not None
    assert isinstance(picked.item.value, ForkPoint)
    assert picked.item.value.turn == 1 and picked.item.value.message_count == 2

    # Special labels for compacted / earlier / disabled / current-only points.
    earlier = datetime(2026, 10, 21, 12, 0, tzinfo=UTC)
    compacted_at = earlier + timedelta(minutes=5)
    later = compacted_at + timedelta(minutes=1)
    compacted_only: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content='summary')], timestamp=compacted_at),
        ModelResponse(parts=[TextPart('reply')]),
    ]
    highlighted = build_fork_menu(compacted_only).highlighted
    assert highlighted is not None
    assert highlighted.label == 'Current conversation'

    with_compacted_prior: list[ModelMessage] = [
        *compacted_only,
        ModelRequest(parts=[UserPromptPart('after', timestamp=later)], run_id='r2'),
        ModelResponse(parts=[TextPart('after reply')], run_id='r2'),
    ]
    items = build_fork_menu(with_compacted_prior)._items  # pyright: ignore[reportPrivateUsage]
    assert [item.label for item in items] == ['1. after (current)', 'Compacted history']

    disabled_prior: list[ModelMessage] = [
        ModelResponse(parts=[TextPart('old reply')]),
        ModelRequest(parts=[UserPromptPart('old prompt', timestamp=earlier)], run_id='r1'),
        ModelRequest(parts=[SystemPromptPart('rewritten', timestamp=compacted_at)]),
    ]
    disabled_output = StringIO()
    monkeypatch.setattr('sys.stdout', disabled_output)
    monkeypatch.setenv('COLUMNS', '140')
    monkeypatch.setenv('LINES', '30')
    # Filtering with `/` can highlight a disabled item; Enter refuses it and Esc cancels out.
    d_keys = iter(['/', 'E', 'a', 'r', 'l', 'i', 'e', 'r', 'enter', 'escape', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.fork.menu_key', lambda: next(d_keys))
    disabled_menu = build_fork_menu(disabled_prior)
    assert [item.label for item in disabled_menu._items] == [  # pyright: ignore[reportPrivateUsage]
        '1. old prompt (current)',
        'Earlier history (predates rewritten context)',
    ]
    assert disabled_menu.run().cancelled
    assert 'Cannot fork here' in disabled_output.getvalue()


async def test_session_fork_at_earlier_point_keeps_original_and_diverges_independently(tmp_path: Path) -> None:
    session = saved_session(tmp_path)
    store = session.conversations
    assert store is not None
    assert session.repl_states is not None

    changes: list[ConversationChanged] = []
    deletes: list[ConversationDeleted] = []
    replayed = 0

    async def on_change(event: ConversationChanged) -> None:
        changes.append(event)

    async def on_delete(event: ConversationDeleted) -> None:
        deletes.append(event)

    async def on_resumed() -> None:
        nonlocal replayed
        replayed += 1

    session.on_change = on_change
    session.on_delete = on_delete
    session.on_resumed = on_resumed

    await session.prompt('turn 1')
    await session.prompt('turn 2')
    await session.prompt('turn 3')
    original_id = session.conversation_id
    original_messages = session.messages
    assert len(original_messages) == 6
    original_repl = session.repl_states.path(original_id)
    assert original_repl is not None
    original_repl.parent.mkdir(parents=True, exist_ok=True)
    original_repl.write_bytes(b'repl-after-turn-3')

    # Fork at turn 1 (first 2 messages): switches into new session, replays kept history, skips stale REPL copy.
    forked = await session.fork(message_count=2)
    assert forked.id != original_id
    assert forked.title == 'turn 1 (fork)'
    assert forked.forked_from is None
    assert session.conversation_id == forked.id
    assert session.messages == original_messages[:2]
    assert replayed == 1
    assert changes[-1] == ConversationChanged(conversation_id=forked.id, title='turn 1 (fork)')
    forked_repl = session.repl_states.path(forked.id)
    assert forked_repl is not None and not forked_repl.exists()

    # Continuing in the fork adds messages only to the fork; original stays intact and resumable.
    await session.prompt('branch B turn 2')
    assert len(session.messages) == 4
    original_saved = await store.get(conversation_id=original_id)
    fork_saved = await store.get(conversation_id=forked.id)
    assert original_saved.messages == original_messages
    assert fork_saved.messages[:2] == original_messages[:2]
    assert len(fork_saved.messages) == 4

    # Resuming the original restores all 3 original turns, and resuming the fork restores the branch.
    restored = saved_session(tmp_path)
    await restored.resume(original_id)
    assert restored.messages == original_messages
    await restored.resume(forked.id)
    assert restored.messages == fork_saved.messages

    # Full-history fork copies REPL state, keeps live transcript (does not replay), and supports explicit ID.
    forked_repl.write_bytes(b'branch-b-repl')
    full_fork = await session.fork(conversation_id=EXPLICIT_ID)
    assert full_fork.id == EXPLICIT_ID
    assert session.messages == fork_saved.messages
    explicit_repl = session.repl_states.path(EXPLICIT_ID)
    assert explicit_repl is not None and explicit_repl.read_bytes() == b'branch-b-repl'
    assert replayed == 1
    assert deletes == [ConversationDeleted(conversation_id=EXPLICIT_ID, reason='reused')]

    # Truncated fork with `repl_states = None` and `show=False` succeeds without touching REPL or replaying.
    session.repl_states = None
    quiet_fork = await session.fork(message_count=2, show=False)
    assert quiet_fork.id != EXPLICIT_ID
    assert len(session.messages) == 2
    assert replayed == 1


async def test_session_fork_validation_and_guards(tmp_path: Path) -> None:
    session = saved_session(tmp_path)
    await session.prompt('only turn')

    with pytest.raises(ValueError, match='out of range'):
        await session.fork(message_count=-1)
    with pytest.raises(ValueError, match='out of range'):
        await session.fork(message_count=99)
    with pytest.raises(ValueError, match='Session persistence is not configured'):
        await Session(Agent(TestModel()), deps=None).fork()

    started = anyio.Event()
    release = anyio.Event()
    agent = Agent(TestModel())

    @agent.tool_plain
    async def wait() -> str:
        started.set()
        await release.wait()
        return 'ok'

    running_session = Session(
        agent,
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'running.db'),
        workspace=tmp_path,
    )
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(running_session.prompt, 'go')
        await started.wait()
        with pytest.raises(RuntimeError, match='Cannot fork a running conversation'):
            await running_session.fork()
        release.set()


@pytest.mark.parametrize('result', [MenuResult(cancelled=True), MenuResult(), pick(None)])
async def test_fork_conversation_cancel_leaves_session_unchanged(tmp_path: Path, result: MenuResult) -> None:
    session = saved_session(tmp_path)
    await session.prompt('first')
    before_id, before_messages = session.conversation_id, session.messages
    script = Script(lists=[result], choices=[], texts=[])
    assert await fork_conversation(session, runners=script.runners) == 'No changes.'
    assert session.conversation_id == before_id
    assert session.messages == before_messages


async def test_fork_conversation_notices_and_edge_cases(tmp_path: Path) -> None:
    # Unconfigured persistence fails fast before opening a menu.
    with pytest.raises(ValueError, match='Session persistence is not configured'):
        await fork_conversation(Session(Agent(TestModel()), deps=None))

    # Unsaved in-memory history (single message) omits the `/resume <original>` hint.
    unsaved = saved_session(tmp_path)
    unsaved.replace_messages([ModelRequest(parts=[UserPromptPart('seed')])])
    seed_point = ForkPoint(turn=1, message_count=1, prompt='seed', response='', current=True)
    notice = await fork_conversation(unsaved, runners=Script(lists=[pick(seed_point)], choices=[], texts=[]).runners)
    assert f'Forked into {unsaved.conversation_id} (1 message).' == notice
    assert 'Return to the original' not in notice

    # Earlier `turn == 0` (compacted history) point formats message count without "after turn 0".
    compacted_session = saved_session(tmp_path)
    compacted_session.replace_messages(
        [
            ModelRequest(parts=[CompactionPart(content='summary')]),
            ModelResponse(parts=[TextPart('old')]),
            ModelRequest(parts=[UserPromptPart('after')], run_id='r2'),
            ModelResponse(parts=[TextPart('new')], run_id='r2'),
        ]
    )
    await compacted_session.commit_messages(compacted_session.messages)
    original_id = compacted_session.conversation_id
    compacted_point = ForkPoint(turn=0, message_count=2, prompt='', response='old', current=False)
    notice = await fork_conversation(
        compacted_session, runners=Script(lists=[pick(compacted_point)], choices=[], texts=[]).runners
    )
    assert notice == (
        f'Forked into {compacted_session.conversation_id} (2 of 4 messages). '
        f'Return to the original with /resume {original_id}. '
        'Files and tool side effects were not undone.'
    )

    # Full-history pick on a saved session keeps the full count and links back to original without side-effects note.
    full_point = ForkPoint(turn=0, message_count=2, prompt='', response='old', current=True)
    parent_id = compacted_session.conversation_id
    full_notice = await fork_conversation(
        compacted_session, runners=Script(lists=[pick(full_point)], choices=[], texts=[]).runners
    )
    assert full_notice == (
        f'Forked into {compacted_session.conversation_id} (2 messages). '
        f'Return to the original with /resume {parent_id}.'
    )


async def test_slash_fork_command_end_to_end_and_without_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = StringIO()
    shell = _shell(tmp_path, output)
    try:
        await shell.session.prompt('first question')
        await shell.session.prompt('second question')
        original_id = shell.session.conversation_id
        original_messages = shell.session.messages
        assert len(original_messages) == 4

        # Without a terminal, bare `/fork` raises the standard menu error instead of hanging on stdin.
        with without_terminal('/fork'):
            with pytest.raises(ValueError, match='/fork opens a terminal menu or prompt'):
                await shell.commands.execute_async('/fork')
        assert shell.session.conversation_id == original_id

        # Picking turn 1 via bare `/fork` creates an independent session and switches into it.
        turn_1 = fork_points(original_messages)[0]
        script = Script(lists=[pick(turn_1)], choices=[], texts=[])
        monkeypatch.setattr(
            'pydantic_ai_pax.runtime.session_runtime.fork_conversation',
            partial(fork_conversation, runners=script.runners),
        )

        notice = await shell.commands.execute_async('/fork')
        forked_id = shell.session.conversation_id
        assert forked_id != original_id
        assert shell.session.messages == original_messages[:2]
        assert notice == (
            f'Forked into {forked_id} after turn 1 (2 of 4 messages). '
            f'Return to the original with /resume {original_id}. '
            'Files and tool side effects were not undone.'
        )
        # Replayed history rendered the kept turn into the console.
        assert 'first question' in output.getvalue()

        # Continue in the fork, then resume the original and the fork via `/resume`.
        await shell.session.prompt('forked follow-up')
        assert len(shell.session.messages) == 4
        assert 'Resumed' in await shell.commands.execute_async(f'/resume {original_id}')
        assert shell.session.conversation_id == original_id
        assert shell.session.messages == original_messages

        assert 'Resumed' in await shell.commands.execute_async(f'/resume {forked_id}')
        assert shell.session.conversation_id == forked_id
        assert len(shell.session.messages) == 4
        assert shell.session.messages[:2] == original_messages[:2]
    finally:
        await shell.close('exit')

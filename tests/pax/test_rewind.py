"""Rewind menus preserve valid history boundaries and commit before editing a draft."""

from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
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
from pydantic_ai_harness.step_persistence.conversations import SessionConflict
from pydantic_ai_harness.sub_agents import DelegationTask
from pydantic_ai_pax import chat
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Conversation, Transcript
from pydantic_ai_pax.runtime.rewind import ForkPoint, RewindPoint, fork_points
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.ui.menus.fork import build_fork_menu
from pydantic_ai_pax.ui.menus.rewind import build_rewind_menu, rewind
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from tests.pax.menu_script import Script, pick
from tests.pax.test_compaction import make_plugin, two_turns
from tests.pax.test_live_prompt import editor
from tests.pax.test_sessions import saved_session


@pytest.mark.parametrize('key', ['enter', 'escape', 'ctrl-c'])
def test_menu_selects_run_boundaries_and_sanitizes_preview(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('system')]),
        ModelRequest(parts=[UserPromptPart('first\x1b]52;c;payload\x07')], run_id='first'),
        ModelResponse(parts=[ToolCallPart('tool', {}, 'call')], run_id='first'),
        ModelRequest(parts=[ToolReturnPart('tool', 'done', 'call'), UserPromptPart('steer')], run_id='first'),
        ModelRequest(parts=[UserPromptPart('more steering')], run_id='first'),
        ModelResponse(parts=[TextPart('done')], run_id='first'),
        ModelRequest(
            parts=[RetryFeedbackPart('retry', retry=RetryInfo(cause='model_retry')), UserPromptPart('not a boundary')]
        ),
        ModelRequest(parts=[UserPromptPart('second')], run_id='second'),
        ModelResponse(parts=[TextPart('legacy answer')]),
    ]
    output = StringIO()
    monkeypatch.setattr('sys.stdout', output)
    keys = iter(['down', key])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.rewind.menu_key', lambda: next(keys))
    result = build_rewind_menu(messages).run()
    if key == 'enter':
        assert result.item is not None
        assert result.item.value == RewindPoint(message_index=1, text='first\x1b]52;c;payload\x07', images=())
    else:
        assert result.cancelled
    # The menu paints CRLF rows, and Rich 15.0.0's `from_ansi` blanks each one:
    # https://github.com/Textualize/rich/issues/4090
    text = ' '.join(Text.from_ansi(output.getvalue().replace('\r\n', '\n')).plain.split())
    assert 'Rewind conversation' in text and '/ search - Enter rewind - Esc cancel' in text
    assert 'Files and tool side effects' in text and 'are NOT undone.' in text
    assert 'Replaces your current draft' in text and 'and its attachments.' in text
    assert 'steering' not in text and 'not a boundary' not in text
    assert '\x1b]52;' not in output.getvalue() and '\x07' not in output.getvalue()


def test_background_task_reports_are_not_rewind_points(monkeypatch: pytest.MonkeyPatch) -> None:
    record = DelegationTask(
        id='a' * 32, agent_name='worker', prompt='p', conversation_id='c', status='finished', outcome='ok'
    )
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('first')], run_id='first'),
        ModelResponse(parts=[TextPart('launched')], run_id='first'),
        ModelRequest(parts=[record.report()], run_id='report'),
        ModelResponse(parts=[TextPart('reviewed')], run_id='report'),
    ]
    output = StringIO()
    monkeypatch.setattr('sys.stdout', output)
    keys = iter(['enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.rewind.menu_key', lambda: next(keys))
    result = build_rewind_menu(messages).run()
    assert result.item is not None
    assert result.item.value == RewindPoint(message_index=0, text='first', images=())
    text = ' '.join(Text.from_ansi(output.getvalue().replace('\r\n', '\n')).plain.split())
    assert '1. first' in text and '2.' not in text and '[attachment]' not in text


@pytest.mark.parametrize(
    'messages', [[], [ModelRequest(parts=[UserPromptPart([ImageUrl('https://example.com/a.png')])])]]
)
def test_empty_and_unsupported_menu_cancels(monkeypatch: pytest.MonkeyPatch, messages: list[ModelMessage]) -> None:
    monkeypatch.setenv('COLUMNS', '140')
    monkeypatch.setenv('LINES', '30')
    output = StringIO()
    monkeypatch.setattr('sys.stdout', output)
    keys = iter(['enter', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.rewind.menu_key', lambda: next(keys))
    result = build_rewind_menu(messages).run()
    assert result.cancelled
    assert 'No earlier prompts' in output.getvalue() or 'unsupported attachment' in output.getvalue()


async def test_compacted_prompts_are_disabled_but_new_turns_can_rewind(monkeypatch: pytest.MonkeyPatch) -> None:
    transcript = Transcript(messages=two_turns(), model=TestModel(custom_output_text='answer and later instruction'))
    plugin = make_plugin(transcript, protected_tokens=1)  # Keeps the last turn verbatim.
    await plugin.commands.execute_async('/compact')
    summary, kept_prompt, _ = transcript.messages
    assert isinstance(summary.parts[0], CompactionPart) and isinstance(kept_prompt.parts[0], UserPromptPart)
    menu = build_rewind_menu(transcript.messages)
    assert menu.highlighted is not None and menu.highlighted.disabled
    monkeypatch.setattr('sys.stdout', StringIO())
    keys = iter(['enter', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.rewind.menu_key', lambda: next(keys))
    assert build_rewind_menu(transcript.messages).run().cancelled

    session = Session(Agent(TestModel()), deps=None, message_history=transcript.messages)
    await session.prompt('after compaction')
    monkeypatch.setattr('sys.stdout', StringIO())
    keys = iter(['down', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.rewind.menu_key', lambda: next(keys))
    result = build_rewind_menu(session.messages).run()
    assert result.item is not None
    assert result.item.value == RewindPoint(message_index=2, text='after compaction', images=())


async def test_prompts_a_compaction_kept_stay_disabled_after_its_request_is_merged() -> None:
    """Continuing merges the summary's request into the oldest prompt it kept, and that request's timestamp wins,
    so the guard reads when the summary was written from the summary part itself."""
    session = Session(Agent(TestModel()), deps=None)
    for text in ('first', 'second', 'third'):
        await session.prompt(text)
    compacted = await compact_now(
        SummarizingCompaction(keep_messages=4),
        session.messages,
        model=TestModel(custom_output_text='summary of the first turns'),
    )
    session = Session(Agent(TestModel()), deps=None, message_history=compacted)
    await session.prompt('after compaction')

    summary_request = session.messages[0]
    assert isinstance(summary_request, ModelRequest)
    assert [type(part) for part in summary_request.parts] == [CompactionPart, UserPromptPart]
    menu = build_rewind_menu(session.messages)
    items = menu._items  # pyright: ignore[reportPrivateUsage]
    assert [(item.value.text, item.disabled) for item in items if isinstance(item.value, RewindPoint)] == [
        ('after compaction', False),
        ('third', True),
        ('second', True),
    ]


async def test_replacement_images_do_not_count_discarded_draft_against_limit() -> None:
    image = BinaryContent(data=b'x' * (9 * 1024 * 1024), media_type='image/png')
    queued_image = BinaryContent(data=b'queued', media_type='image/png')
    point = RewindPoint(message_index=0, text='restore', images=(image, image))
    script = Script(lists=[pick(point)], choices=[], texts=[])
    session = Session(
        Agent(TestModel()),
        deps=None,
        message_history=[ModelRequest(parts=[UserPromptPart(['restore', image, image])])],
    )
    async with editor() as (live, _, _):
        queued = live.images.attach([queued_image])
        live.submit(queued)
        old_draft = live.images.attach([image, image])
        live.buffer.replace(old_draft)
        await rewind(session, live, runners=script.runners)
        assert live.images.resolve(live.buffer.text) == ('restore', [image, image])
        assert live.images.resolve(await live.read()) == ('', [queued_image])
        assert len(live.images.pending) == 3
        with pytest.raises(ValueError, match='expired'):
            live.images.resolve(old_draft)


@pytest.mark.parametrize('index', [0, 2])
async def test_rewind_is_durable_and_restores_images(tmp_path: Path, index: int) -> None:
    session = saved_session(tmp_path)
    image = BinaryImage(data=b'image', media_type='image/png')
    await session.prompt('first', images=[image])
    await session.prompt('second')
    await session.prompt('third')
    before = session.messages
    menu = build_rewind_menu(before[: index + 1])
    assert menu.highlighted is not None
    script = Script(lists=[MenuResult(item=menu.highlighted)], choices=[], texts=[])
    async with editor(key_wait_limit=300) as (live, _, _):
        live.buffer.replace('discard this draft')
        live.buffer.history_index = 0
        async with live.suspended():
            assert 'Conversation rewound' in await rewind(session, live, runners=script.runners)
        text, images = live.images.resolve(live.buffer.text)
        assert text == ('first' if index == 0 else 'second')
        assert images == ([image] if index == 0 else [])
        assert live.buffer.history_index is None
        assert live.history.get_strings() == []
        assert session.messages == before[:index]
        restored = saved_session(tmp_path)
        await restored.resume(session.summary.id)
        assert restored.messages == before[:index]
        await session.prompt(text + ' revised', images=images)
        assert session.messages[:index] == before[:index]
        assert len(session.messages) == index + 2
        assert 'third' not in str(session.messages)


async def test_rewind_neither_replays_nor_undoes_tools(tmp_path: Path) -> None:
    agent = Agent(TestModel(custom_output_text='done'))
    calls = 0
    side_effect = tmp_path / 'tool-output.txt'

    @agent.tool_plain
    def write_file() -> str:
        nonlocal calls
        calls += 1
        side_effect.write_text('external effect')
        return 'written'

    session = Session(agent, deps=None)
    await session.prompt('write a file')
    assert calls == 1
    menu = build_rewind_menu(session.messages)
    script = Script(lists=[MenuResult(item=menu.highlighted)], choices=[], texts=[])
    async with editor() as (live, _, _):
        await rewind(session, live, runners=script.runners)
        assert live.buffer.text == 'write a file'
    assert session.messages == [] and calls == 1
    assert side_effect.read_text() == 'external effect'


@pytest.mark.parametrize('result', [MenuResult(cancelled=True), MenuResult(), pick(None)])
async def test_cancel_preserves_history_draft_and_attachments(tmp_path: Path, result: MenuResult) -> None:
    session = saved_session(tmp_path)
    await session.prompt('original')
    before, summary = session.messages, session.summary
    async with editor() as (live, _, _):
        marker = live.images.attach([BinaryContent(data=b'draft', media_type='image/png')])
        live.buffer.replace(marker + 'draft')
        pending = dict(live.images.pending)
        script = Script(lists=[result], choices=[], texts=[])
        assert await rewind(session, live, runners=script.runners) == 'No changes.'
        assert live.buffer.text == marker + 'draft' and live.images.pending == pending
    assert session.messages == before and session.summary == summary


async def test_save_conflict_preserves_history_and_draft(tmp_path: Path) -> None:
    session = saved_session(tmp_path)
    await session.prompt('original')
    other = saved_session(tmp_path)
    await other.resume(session.summary.id)
    await other.prompt('saved elsewhere')
    before = session.messages
    point = RewindPoint(message_index=0, text='original', images=())
    script = Script(lists=[pick(point)], choices=[], texts=[])
    async with editor(key_wait_limit=300) as (live, _, _):
        live.buffer.replace('keep draft')
        with pytest.raises(SessionConflict):
            await rewind(session, live, runners=script.runners)
        assert live.buffer.text == 'keep draft'
    assert session.messages == before


@pytest.mark.parametrize('outcome', ['rewind', 'cancel', 'error'])
async def test_shell_opens_rewind_between_turns_and_releases_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    read = LivePrompt.read
    reads = 0
    before: list[ModelMessage] = []
    after: list[ModelMessage] = []

    async def request(live: LivePrompt) -> str:
        nonlocal reads
        reads += 1
        if reads <= 2:
            live.submit('first' if reads == 1 else 'second')
        elif reads == 3:
            live.buffer.replace('my draft')
            live.dismiss_completions()
            live.feed('escape')
            live.feed('escape')
        else:
            assert live.buffer.text == ('second' if outcome == 'rewind' else 'my draft')
            live.submit('/exit')
        return await read(live)

    async def choose(conversation: Conversation, live: LivePrompt) -> str:
        assert live.keys._stack is None  # pyright: ignore[reportPrivateUsage]
        before.extend(conversation.messages)
        if outcome == 'error':
            raise ValueError('save failed')
        menu = build_rewind_menu(conversation.messages)
        script = Script(lists=[MenuResult(item=menu.highlighted, cancelled=outcome == 'cancel')], choices=[], texts=[])
        result = await rewind(conversation, live, runners=script.runners)
        after.extend(conversation.messages)
        return result

    monkeypatch.setattr(LivePrompt, 'read', request)
    monkeypatch.setattr('pydantic_ai_pax.runtime.session_runtime.rewind', choose)
    output = StringIO()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        await chat(
            Agent(TestModel(custom_output_text='answer')),
            deps=None,
            console=Console(file=output, force_terminal=True, width=100),
            store=SettingsStore(tmp_path / 'config.db'),
        )
    assert reads == 4 and len(before) == 4
    assert after == (before[:2] if outcome == 'rewind' else before if outcome == 'cancel' else [])
    assert {'rewind': 'Conversation rewound', 'cancel': 'No changes.', 'error': 'Rewind failed: save failed'}[
        outcome
    ] in output.getvalue()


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

    compacted = await compact_now(
        SummarizingCompaction(keep_messages=4),
        session.messages,
        model=TestModel(custom_output_text='summary of turn 1'),
    )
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
    output = StringIO()
    monkeypatch.setattr('sys.stdout', output)
    keys = iter(['enter', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.fork.menu_key', lambda: next(keys))
    assert build_fork_menu([]).run().cancelled
    assert 'No turns to fork yet.' in output.getvalue()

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
    d_keys = iter(['/', 'E', 'a', 'r', 'l', 'i', 'e', 'r', 'enter', 'escape', 'escape'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.fork.menu_key', lambda: next(d_keys))
    disabled_menu = build_fork_menu(disabled_prior)
    assert [item.label for item in disabled_menu._items] == [  # pyright: ignore[reportPrivateUsage]
        '1. old prompt (current)',
        'Earlier history (predates rewritten context)',
    ]
    assert disabled_menu.run().cancelled
    assert 'Cannot fork here' in disabled_output.getvalue()


def test_rewind_menu_searches_and_wraps_its_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('COLUMNS', '80')
    monkeypatch.setenv('LINES', '30')
    output = StringIO()
    monkeypatch.setattr('sys.stdout', output)
    long_prompt = 'design the schema ' + 'carefully ' * 20 + 'zebratail'
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(long_prompt)], run_id='r1'),
        ModelResponse(parts=[TextPart('schema ready')], run_id='r1'),
        ModelRequest(parts=[UserPromptPart('add OAuth login')], run_id='r2'),
        ModelResponse(parts=[TextPart('oauth ready')], run_id='r2'),
    ]
    keys = iter(['/', *'design', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.rewind.menu_key', lambda: next(keys))
    result = build_rewind_menu(messages).run()
    assert result.item is not None and result.item.value == RewindPoint(message_index=0, text=long_prompt, images=())
    text = Text.from_ansi(output.getvalue().replace('\r\n', '\n')).plain
    assert '/ search - Enter rewind - Esc cancel' in text
    assert 'zebratail' in text

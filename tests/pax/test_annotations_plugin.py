"""The built-in `annotations` plugin: a mouse selection becomes a pending note that reaches the model's next request.

Not VCR tests: no provider request is involved. A `FunctionModel` records what each request holds, and the rest drive
the plugin and the live prompt in process.
"""

from __future__ import annotations

import io
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSource,
    PartEndEvent,
    PartStartEvent,
    TextContent,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.annotations import Annotation, QuotePart, QuoteTarget
from pydantic_ai_pax.builtin_plugins import annotations as plugin_module
from pydantic_ai_pax.builtin_plugins.annotations import AnnotationsPlugin, parse_answer
from pydantic_ai_pax.builtin_plugins.annotations.store import PendingAnnotationStore
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ConversationDeleted,
    LoadedPlugin,
    PluginHost,
    SessionStart,
    Transcript,
    TranscriptBlock,
    TranscriptSelection,
    TurnEnd,
    load_plugin,
)
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.surface_terminal import SurfaceTerminal
from tests.pax.test_prompt_surface import drag, press, release

ANSWER = 'Run the **migration** behind a flag.'


def history(*texts: str) -> list[ModelMessage]:
    messages: list[ModelMessage] = []
    for text in texts:
        messages += [ModelRequest.user_text_prompt('go'), ModelResponse(parts=[TextPart(text)], run_id='run-1')]
    return messages


def loaded(
    tmp_path: Path,
    *,
    messages: Sequence[ModelMessage] = (),
    conversation_id: str = 'c1',
    database: bool = True,
    blocks: Sequence[TranscriptBlock] = (),
) -> tuple[LoadedPlugin[None], Transcript, PendingAnnotationStore]:
    conversation = Transcript(messages=messages, conversation_id=conversation_id)
    host = PluginHost[None](
        name='annotations',
        console=Console(file=io.StringIO()),
        settings={},
        conversation=conversation,
        settings_database=tmp_path / 'config.db' if database else None,
        transcript_blocks=lambda: blocks,
    )
    return load_plugin(AnnotationsPlugin, host), conversation, PendingAnnotationStore(tmp_path / 'sessions.db')


def selection(conversation: Transcript, *, start: int = 0, end: int = 12) -> TranscriptSelection:
    response = next(m for m in reversed(conversation.messages) if isinstance(m, ModelResponse))
    return TranscriptSelection(block=TranscriptBlock(response=response, part_index=0), start=start, end=end)


def recording(seen: list[list[ModelMessage]]) -> FunctionModel:
    """A model that calls the agent's tool on its first request and answers on the next."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        if len(seen) == 1 and info.function_tools:
            return ModelResponse(parts=[ToolCallPart('step', {})])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(respond)


def quotes(messages: Sequence[ModelMessage]) -> list[QuotePart]:
    return [p for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, QuotePart)]


def shown_quotes(messages: Sequence[ModelMessage]) -> list[str]:
    """The `<quote>` tags the model sees: it gets each `QuotePart` as user-channel text."""
    tags: list[str] = []
    for message in messages:
        for part in message.parts if isinstance(message, ModelRequest) else ():
            if isinstance(part, UserPromptPart):
                content = part.content
                if not isinstance(content, str):
                    content = ''.join(item.content for item in content if isinstance(item, TextContent))
                if content.startswith('<quote'):
                    tags += re.findall(r'<quote [^>]*>', content)
    return tags


def agent_with(plugin: LoadedPlugin[None], model: FunctionModel | TestModel) -> Agent[None, str]:
    return Agent(model, deps_type=type(None), capabilities=list(plugin.capabilities))


def printed(plugin: LoadedPlugin[None]) -> str:
    output = plugin.host.console.file
    assert isinstance(output, io.StringIO)
    return output.getvalue()


def answering(monkeypatch: pytest.MonkeyPatch, *answers: str | None) -> list[str]:
    """Make the selection prompt return `answers` in turn, and list the prompts it was shown."""
    asked: list[str] = []
    remaining = iter(answers)

    async def read_line(prompt: str, *, console: Console, hidden: bool = False) -> str | None:
        asked.append(prompt)
        return next(remaining)

    monkeypatch.setattr(plugin_module, 'read_line', read_line)
    return asked


@pytest.mark.parametrize(
    ('answer', 'expected'),
    [
        ('+', ('thumbs_up', None)),
        (' - ', ('thumbs_down', None)),
        ('?', ('question', None)),
        (':shipit:', ('shipit', None)),
        (':tada', ('tada', None)),
        ('no, split it', (None, 'no, split it')),
        (':Not A Name:', (None, ':Not A Name:')),
        ('   ', (None, None)),
        ('', (None, None)),
    ],
)
def test_parse_answer(answer: str, expected: tuple[str | None, str | None]) -> None:
    assert parse_answer(answer) == expected


async def test_pending_annotations_survive_the_process(tmp_path: Path) -> None:
    store = PendingAnnotationStore(tmp_path / 'sessions.db')
    assert await store.pending('c1') == []
    await store.remove('c1', ['q1'])
    await store.delete('c1')
    target = QuoteTarget(run_id='run-1', response_index=0, part_index=0, start=0, end=3)
    first = Annotation(id='q1', quote='Run', reaction='thumbs_up', target=target)
    second = Annotation(id='q2', quote='the', reply='why?')
    await store.add('c1', first)
    await store.add('c1', second)
    await store.add('c2', Annotation(id='q1', quote='other', reaction='shipit'))
    again = PendingAnnotationStore(tmp_path / 'sessions.db')
    assert await again.pending('c1') == [first, second]
    await again.remove('c1', ['q1'])
    assert await again.pending('c1') == [second]
    await again.delete('c1')
    assert await again.pending('c1') == []
    assert [a.id for a in await again.pending('c2')] == ['q1']


async def test_a_table_with_a_column_from_a_later_build_still_takes_notes(tmp_path: Path) -> None:
    with closing(sqlite3.connect(tmp_path / 'sessions.db')) as connection:
        connection.execute(
            'CREATE TABLE pax_annotations_pending (conversation_id TEXT NOT NULL, id TEXT NOT NULL, quote TEXT NOT NULL, '
            'reaction TEXT, reply TEXT, run_id TEXT, response_index INTEGER, part_index INTEGER, start INTEGER, '
            'stop INTEGER, added_later TEXT, PRIMARY KEY (conversation_id, id))'
        )
        connection.commit()
    store = PendingAnnotationStore(tmp_path / 'sessions.db')
    await store.add('c1', Annotation(id='q1', quote='Run', reaction='thumbs_up'))
    assert [a.id for a in await store.pending('c1')] == ['q1']


async def test_a_database_that_fails_raises_user_error(tmp_path: Path) -> None:
    broken = tmp_path / 'sessions.db'
    broken.write_bytes(b'not a database' * 100)
    store = PendingAnnotationStore(broken)
    with pytest.raises(UserError, match='Could not read or save pending annotations'):
        await store.pending('c1')
    with pytest.raises(UserError, match='Could not read or save pending annotations'):
        await store.add('c1', Annotation(id='q1', quote='x', reaction='a'))
    other = tmp_path / 'other.db'
    with closing(sqlite3.connect(other)) as connection:
        connection.execute('CREATE TABLE unrelated (x)')
    assert await PendingAnnotationStore(other).pending('c1') == []


async def test_a_selection_reacts_and_the_note_waits_for_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin, conversation, store = loaded(tmp_path, messages=history(ANSWER))
    asked = answering(monkeypatch, '+', 'drop it', '', None)
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    assert plugin.status_segments[0]() == ''
    await plugin.dispatch(selection(conversation))
    await plugin.dispatch(selection(conversation, start=8, end=21))
    await plugin.dispatch(selection(conversation))
    await plugin.dispatch(selection(conversation))
    assert asked[0].startswith('"Run the **mi"') and len(asked) == 4
    first, second = await store.pending('c1')
    assert (first.id, first.reaction, first.quote) == ('q1', 'thumbs_up', 'Run the **mi')
    assert (second.id, second.reply, second.quote) == ('q2', 'drop it', '**migration**')
    assert second.target == QuoteTarget(run_id='run-1', response_index=0, part_index=0, start=8, end=21)
    assert plugin.status_segments[0]() == '2 pending notes'

    seen: list[list[ModelMessage]] = []
    agent = agent_with(plugin, recording(seen))
    result = await agent.run('next', message_history=conversation.messages, conversation_id='c1')
    assert shown_quotes(seen[0]) == ['<quote id="q1" reaction="thumbs_up">', '<quote id="q2">']
    assert [p.id for p in quotes(result.all_messages())] == ['q1', 'q2']
    await conversation.commit_messages(result.all_messages())
    await plugin.dispatch(TurnEnd(text='next', outcome='completed'))
    assert await store.pending('c1') == []
    assert plugin.status_segments[0]() == ''


async def test_the_target_is_the_response_position_in_its_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Responses without text count too; a response the history does not hold yet gets no target."""
    call = ModelResponse(parts=[ToolCallPart('step', {})], run_id='run-2')
    answer = ModelResponse(parts=[TextPart('Earlier words here.')], run_id='run-2')
    other = ModelResponse(parts=[TextPart('Other run.')], run_id='run-1')
    plugin, _, store = loaded(tmp_path, messages=[other, call, call, answer])
    answering(monkeypatch, '+', '+')
    await plugin.dispatch(TranscriptSelection(block=TranscriptBlock(response=answer, part_index=0), start=0, end=7))
    running = TranscriptBlock(response=ModelResponse(parts=[TextPart('Running words.')], run_id='run-2'), part_index=0)
    await plugin.dispatch(TranscriptSelection(block=running, start=0, end=7))
    first, second = await store.pending('c1')
    assert first.target == QuoteTarget(run_id='run-2', response_index=2, part_index=0, start=0, end=7)
    assert second.target is None


async def test_a_note_made_while_the_agent_works_joins_its_next_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin, conversation, store = loaded(tmp_path, messages=history(ANSWER))
    answering(monkeypatch, '+')
    seen: list[list[ModelMessage]] = []
    agent = agent_with(plugin, recording(seen))

    @agent.tool_plain
    async def step() -> str:
        await plugin.dispatch(selection(conversation))
        return 'stepped'

    result = await agent.run('next', message_history=conversation.messages, conversation_id='c1')
    assert shown_quotes(seen[0]) == []
    assert shown_quotes(seen[1]) == ['<quote id="q1" reaction="thumbs_up" sent="mid_turn">']
    await conversation.commit_messages(result.all_messages())
    await plugin.dispatch(TurnEnd(text='next', outcome='completed'))
    assert await store.pending('c1') == []


async def test_a_second_note_in_the_same_turn_gets_a_fresh_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A note sent mid-turn stays in the store until the turn is saved, so its id is not free for the next one."""
    plugin, conversation, store = loaded(tmp_path, messages=history(ANSWER))
    answering(monkeypatch, '+', None, '-')
    seen: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        return ModelResponse(parts=[ToolCallPart('step', {})] if len(seen) < 4 else [TextPart('done')])

    agent = agent_with(plugin, FunctionModel(respond))

    @agent.tool_plain
    async def step() -> str:
        await plugin.dispatch(selection(conversation))
        return 'stepped'

    result = await agent.run('next', message_history=conversation.messages, conversation_id='c1')
    assert shown_quotes(seen[3]) == [
        '<quote id="q1" reaction="thumbs_up" sent="mid_turn">',
        '<quote id="q2" reaction="thumbs_down" sent="mid_turn">',
    ]
    await conversation.commit_messages(result.all_messages())
    await plugin.dispatch(TurnEnd(text='next', outcome='completed'))
    assert await store.pending('c1') == []


async def test_a_note_sent_mid_turn_survives_an_exit_before_the_turn_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row goes once the saved history holds the note, not when a request carries it."""
    plugin, conversation, store = loaded(tmp_path, messages=history(ANSWER))
    answering(monkeypatch, '+')
    seen: list[list[ModelMessage]] = []
    agent = agent_with(plugin, recording(seen))

    @agent.tool_plain
    async def step() -> str:
        await plugin.dispatch(selection(conversation))
        return 'stepped'

    await agent.run('next', message_history=conversation.messages, conversation_id='c1')
    assert shown_quotes(seen[1]) == ['<quote id="q1" reaction="thumbs_up" sent="mid_turn">']
    assert [a.id for a in await store.pending('c1')] == ['q1']

    # Pax exits here: the turn was never saved, so the resumed conversation has only the earlier history.
    resumed, _, _ = loaded(tmp_path, messages=history(ANSWER))
    again: list[list[ModelMessage]] = []
    await agent_with(resumed, recording(again)).run('again', message_history=history(ANSWER), conversation_id='c1')
    assert shown_quotes(again[0]) == ['<quote id="q1" reaction="thumbs_up">']


async def test_runs_that_are_not_turns_leave_pending_notes_alone(tmp_path: Path) -> None:
    """A Monty cell or a task prompt runs under the conversation's id with an empty history: it neither sends nor cuts."""
    plugin, _, store = loaded(tmp_path, messages=history(ANSWER))
    await store.add('c1', Annotation(id='q1', quote='Run the', reaction='thumbs_up'))
    for marker in ('clai2_monty_cell', 'clai2_task_prompt'):
        seen: list[list[ModelMessage]] = []
        await agent_with(plugin, recording(seen)).run('cell', conversation_id='c1', metadata={marker: True})
        assert shown_quotes(seen[0]) == []
        assert [a.id for a in await store.pending('c1')] == ['q1']


async def test_a_fork_does_not_copy_pending_notes(tmp_path: Path) -> None:
    plugin, conversation, store = loaded(tmp_path, messages=history(ANSWER))
    await store.add('c1', Annotation(id='q1', quote='Run the', reaction='thumbs_up'))
    first: list[list[ModelMessage]] = []
    await agent_with(plugin, recording(first)).run(
        'in the fork', message_history=conversation.messages, conversation_id='fork-1'
    )
    assert shown_quotes(first[0]) == []
    assert [a.id for a in await store.pending('c1')] == ['q1']
    second: list[list[ModelMessage]] = []
    await agent_with(plugin, recording(second)).run(
        'in the original', message_history=conversation.messages, conversation_id='c1'
    )
    assert shown_quotes(second[0]) == ['<quote id="q1" reaction="thumbs_up">']


async def test_a_rewind_keeps_a_note_whose_text_survives_and_drops_one_that_was_cut(tmp_path: Path) -> None:
    plugin, conversation, store = loaded(tmp_path, messages=history('First answer here.', 'Second answer here.'))
    await store.add('c1', Annotation(id='q1', quote='First answer', reaction='thumbs_up'))
    await store.add('c1', Annotation(id='q2', quote='Second answer', reply='why'))
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    assert plugin.status_segments[0]() == '2 pending notes'
    await conversation.commit_messages(conversation.messages[:2])
    seen: list[list[ModelMessage]] = []
    await agent_with(plugin, recording(seen)).run('again', message_history=conversation.messages, conversation_id='c1')
    assert shown_quotes(seen[0]) == ['<quote id="q1" reaction="thumbs_up">']
    assert plugin.status_segments[0]() == '1 pending note'
    assert [a.id for a in await store.pending('c1')] == ['q1']
    assert 'Dropped 1 pending note: the text it quotes is no longer in the conversation.' in printed(plugin)


async def test_a_store_that_fails_costs_the_run_nothing(tmp_path: Path) -> None:
    plugin, conversation, _ = loaded(tmp_path, messages=history(ANSWER))
    (tmp_path / 'sessions.db').write_bytes(b'not a database' * 100)
    seen: list[list[ModelMessage]] = []
    await agent_with(plugin, recording(seen)).run('next', message_history=conversation.messages, conversation_id='c1')
    assert shown_quotes(seen[0]) == []
    assert 'Pending notes not delivered. Could not read or save pending annotations' in printed(plugin)


async def test_a_store_that_fails_to_write_does_not_fail_the_selection_or_the_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin, conversation, _ = loaded(tmp_path, messages=history(ANSWER))
    (tmp_path / 'sessions.db').write_bytes(b'not a database' * 100)
    answering(monkeypatch, '+')
    await plugin.dispatch(selection(conversation))
    assert 'Pending note not saved. Could not read or save pending annotations' in printed(plugin)
    await plugin.dispatch(ConversationDeleted(conversation_id='c1'))
    assert 'Pending notes not dropped. Could not read or save pending annotations' in printed(plugin)


async def test_a_rewind_drops_a_note_whose_run_was_cut_though_another_run_repeats_its_words(tmp_path: Path) -> None:
    kept = [ModelRequest.user_text_prompt('one'), ModelResponse(parts=[TextPart('Shared words here.')], run_id='run-1')]
    cut = [ModelRequest.user_text_prompt('two'), ModelResponse(parts=[TextPart('Shared words here.')], run_id='run-2')]
    plugin, _, store = loaded(tmp_path, messages=[*kept, *cut])
    for id_, run_id in (('q1', 'run-1'), ('q2', 'run-2'), ('q3', None)):
        target = QuoteTarget(run_id=run_id, response_index=0, part_index=0, start=0, end=6)
        await store.add('c1', Annotation(id=id_, quote='Shared words', reaction='thumbs_up', target=target))
    await store.add('c1', Annotation(id='q4', quote='Shared words', reaction='thumbs_up'))
    seen: list[list[ModelMessage]] = []
    await agent_with(plugin, recording(seen)).run('again', message_history=kept, conversation_id='c1')
    assert shown_quotes(seen[0]) == [f'<quote id="{n}" reaction="thumbs_up">' for n in ('q1', 'q3', 'q4')]
    assert [a.id for a in await store.pending('c1')] == ['q1', 'q3', 'q4']


async def test_a_store_that_fails_at_session_start_does_not_fail_the_plugin(tmp_path: Path) -> None:
    plugin, _, _ = loaded(tmp_path)
    (tmp_path / 'sessions.db').write_bytes(b'not a database' * 100)
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    assert 'Pending notes not read. Could not read or save pending annotations' in printed(plugin)
    assert plugin.status_segments[0]() == ''


async def test_a_rewind_past_a_delivery_does_not_bring_the_note_back(tmp_path: Path) -> None:
    plugin, conversation, store = loaded(tmp_path, messages=history(ANSWER))
    await store.add('c1', Annotation(id='q1', quote='Run the', reaction='thumbs_up'))
    agent = agent_with(plugin, TestModel())
    result = await agent.run('next', message_history=conversation.messages, conversation_id='c1')
    await conversation.commit_messages(result.all_messages())
    await plugin.dispatch(TurnEnd(text='next', outcome='completed'))
    await conversation.commit_messages(history(ANSWER))
    seen: list[list[ModelMessage]] = []
    await agent_with(plugin, recording(seen)).run('again', message_history=conversation.messages, conversation_id='c1')
    assert shown_quotes(seen[0]) == []


async def test_several_cut_notes_are_reported_together(tmp_path: Path) -> None:
    plugin, _, store = loaded(tmp_path, messages=history('Kept text.'))
    for n in (1, 2):
        await store.add('c1', Annotation(id=f'q{n}', quote=f'gone {n}', reaction='thumbs_up'))
    await plugin.dispatch(TurnEnd(text='x', outcome='completed'))
    assert 'Dropped 2 pending notes: the text they quote is no longer in the conversation.' in printed(plugin)
    assert await store.pending('c1') == []


async def test_ids_continue_after_what_the_history_and_the_store_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    delivered = ModelRequest(
        parts=[
            QuotePart(content='Run', source=ModelSource('assistant'), id='q4'),
            QuotePart(content='Run', source=ModelSource('assistant'), id='custom'),
        ]
    )
    plugin, conversation, store = loaded(tmp_path, messages=[delivered, *history(ANSWER)])
    await store.add('c1', Annotation(id='q7', quote='Run', reaction='thumbs_up'))
    answering(monkeypatch, '+')
    await plugin.dispatch(selection(conversation))
    assert [a.id for a in await store.pending('c1')] == ['q7', 'q8']


async def test_deleting_a_conversation_drops_its_notes(tmp_path: Path) -> None:
    plugin, _, store = loaded(tmp_path)
    await store.add('c1', Annotation(id='q1', quote='x', reaction='thumbs_up'))
    await plugin.dispatch(ConversationChanged(conversation_id='c1', title=None))
    assert plugin.status_segments[0]() == '1 pending note'
    await plugin.dispatch(ConversationDeleted(conversation_id='c1'))
    assert await store.pending('c1') == []
    assert plugin.status_segments[0]() == ''


async def test_without_a_settings_database_the_plugin_does_nothing(tmp_path: Path) -> None:
    plugin, conversation, _ = loaded(tmp_path, messages=history(ANSWER), database=False)
    assert plugin.capabilities == ()
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    await plugin.dispatch(ConversationChanged(conversation_id='c1', title=None))
    await plugin.dispatch(ConversationDeleted(conversation_id='c1'))
    await plugin.dispatch(TurnEnd(text='x', outcome='completed'))
    await plugin.dispatch(selection(conversation))
    assert plugin.status_segments[0]() == ''


async def test_a_mouse_drag_in_the_transcript_saves_a_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = answering(monkeypatch, ':shipit:')
    saved_note = anyio.Event()
    add = PendingAnnotationStore.add

    async def add_then_signal(self: PendingAnnotationStore, conversation_id: str, annotation: Annotation) -> None:
        await add(self, conversation_id, annotation)
        saved_note.set()

    monkeypatch.setattr(PendingAnnotationStore, 'add', add_then_signal)
    terminal = SurfaceTerminal(width=80, height=12)
    surface = PromptSurface(output=terminal, size=lambda: (80, 12))
    surface.full_screen = True
    console = Console(file=surface, force_terminal=True, width=80)
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=console,
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[PluginSettings(id='annotations', factory='pydantic_ai_pax.builtin_plugins.annotations')],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    answer = TextPart(ANSWER)
    shell.session.replace_messages([ModelResponse(parts=[answer], run_id='run-1')])
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)
    await renderer.on_stream_event(PartStartEvent(index=0, part=answer))
    await renderer.on_stream_event(PartEndEvent(index=0, part=answer))
    await renderer.finish()
    surface.paint(('> ',))
    row = next(index for index, line in enumerate(terminal.lines()) if 'migration' in line)
    line = terminal.lines()[row]
    surface.transcript_key('mouse', press(line.index('the') + 1, row + 1))
    surface.transcript_key('mouse', drag(line.index('behind') + 3, row + 1))
    assert surface.transcript_key('mouse', release(line.index('behind') + 3, row + 1))
    shell.select(surface.selected_spans)
    store = PendingAnnotationStore(tmp_path / 'sessions.db')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await saved_note.wait()
    await shell.loader.close('exit')
    saved = await store.pending(shell.session.conversation_id)
    assert [(a.quote, a.reaction) for a in saved] == [('the **migration** behind', 'shipit')]
    assert asked[0].startswith('"the **migration** behind"')

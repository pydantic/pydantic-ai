"""Compaction events and saved `CompactionPart` summaries in terminal, compact transcript, `/resume`, and web protocol.

Browser click-to-expand coverage for the web UI `Compaction` component lives in `tests/pax/browser/test_web_browser.py`.
Not VCR tests: these tests drive the terminal renderers and web event translator with synthetic events
and `TestModel`, making no provider requests.
"""

import io
from collections.abc import AsyncIterable

import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    CompactionEndEvent,
    CompactionPart,
    CompactionRecord,
    CompactionStartEvent,
    FunctionToolCallEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, UserPromptPart
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import SummarizingCompaction
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    RESULT_CHARS,
    CompactionDone,
    CompactionSkipped,
    EventTranslator,
    Item,
    ItemAdded,
    ItemLog,
    history_entries,
)
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering.compact_renderer import CompactStreamRenderer
from pydantic_ai_pax.ui.rendering.compaction import (
    compaction_end_label,
    compaction_handler_label,
    compaction_part_label,
    compaction_reason_label,
    compaction_start_label,
    compaction_summary,
    is_effective_compaction,
)
from pydantic_ai_pax.ui.rendering.history import render_history
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer


def _start_event(reason: str = 'threshold', *, cancelled: bool = False) -> CompactionStartEvent:
    return CompactionStartEvent(
        reason=reason,
        model_name='test-model',
        provider_name='test',
        messages_before=12,
        cancelled=cancelled,
    )


def _end_event(
    *,
    handler: str = 'summarizing',
    reason: str = 'threshold',
    part: CompactionPart | None = None,
    messages_before: int = 12,
    messages_after: int = 4,
) -> CompactionEndEvent:
    return CompactionEndEvent(
        record=CompactionRecord(
            part=part if part is not None else CompactionPart(content='## Summary\n- Kept key decisions'),
            handler=handler,
            reason=reason,
            model_name='test-model',
            provider_name='test',
            messages_before=messages_before,
            messages_after=messages_after,
            kept_from=1,
            part_message_index=0,
            part_index=0,
        )
    )


def _surface_rows(surface: PromptSurface, *, width: int = 100) -> list[str]:
    rows = [Text.from_ansi(row).plain for row in surface.transcript.frame(width=width, height=200).rows]
    while rows and not rows[-1]:
        rows.pop()
    return rows


def test_compaction_labels_cover_reasons_handlers_and_part_kinds() -> None:
    assert compaction_reason_label('threshold') == 'threshold'
    assert compaction_reason_label('context_overflow') == 'context overflow'
    assert compaction_reason_label('model_requested') == 'model requested'
    assert compaction_reason_label('custom_reason') == 'custom reason'
    assert compaction_handler_label('native') == 'native'
    assert compaction_handler_label('summarizing') == 'summary'
    assert compaction_handler_label('sliding_window') == 'sliding window'
    assert compaction_handler_label('my_handler') == 'my handler'

    assert compaction_start_label(_start_event('threshold')) == 'Compacting history (threshold)...'
    assert compaction_start_label(_start_event('')) == 'Compacting history...'
    assert (
        compaction_end_label(_end_event(handler='native', reason='context_overflow'))
        == 'Compacted 12 messages down to 4 (native, context overflow)'
    )
    assert compaction_end_label(_end_event(handler='', reason='')) == 'Compacted 12 messages down to 4'

    summary_part = CompactionPart(content='  Summary text  ')
    native_part = CompactionPart(content='Anthropic summary', provider_name='anthropic')
    opaque_part = CompactionPart(encrypted_content='enc', provider_name='openai')
    opaque_no_provider = CompactionPart(kind='opaque')
    truncated_part = CompactionPart(content='Dropped earlier messages.', kind='truncation')
    empty_part = CompactionPart()

    assert is_effective_compaction(summary_part)
    assert is_effective_compaction(opaque_part)
    assert not is_effective_compaction(empty_part)
    assert compaction_part_label(summary_part) == 'Compacted history (summary)'
    assert compaction_part_label(native_part) == 'Compacted history (native, anthropic)'
    assert compaction_part_label(opaque_part) == 'Compacted history (native, openai)'
    assert compaction_part_label(opaque_no_provider) == 'Compacted history (native)'
    assert compaction_part_label(truncated_part) == 'Compacted history (truncated)'
    assert compaction_summary(summary_part) == 'Summary text'
    assert compaction_summary(opaque_part) == ''


async def test_stream_renderer_renders_and_expands_live_compaction() -> None:
    surface = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=100)
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)

    await renderer.on_stream_event(_start_event('threshold'))
    assert _surface_rows(surface) == ['○ Compacting history (threshold)...']

    await renderer.on_stream_event(_end_event(handler='summarizing', reason='threshold'))
    collapsed = _surface_rows(surface)
    assert collapsed == ['● Compacted 12 messages down to 4 (summary, threshold) · ctrl+o to expand']

    # Narrow width truncates the header before appending the expand hint.
    narrow = _surface_rows(surface, width=42)
    assert len(narrow) == 1 and narrow[0].endswith('· ctrl+o to expand')
    # Very narrow width drops the expand hint instead of overflowing.
    tiny = _surface_rows(surface, width=20)
    assert len(tiny) == 1 and 'ctrl+o' not in tiny[0]

    assert surface.transcript.toggle_details() is True
    expanded = '\n'.join(_surface_rows(surface))
    assert '● Compacted 12 messages down to 4 (summary, threshold)' in expanded
    assert 'Kept key decisions' in expanded


async def test_stream_renderer_handles_cancelled_skipped_opaque_and_non_tty_compaction() -> None:
    # Cancelled start emits nothing; declined start clears on subsequent output.
    surface = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=100)
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)

    await renderer.on_stream_event(_start_event(cancelled=True))
    assert _surface_rows(surface) == []

    await renderer.on_stream_event(_start_event('threshold'))
    assert _surface_rows(surface) == ['○ Compacting history (threshold)...']
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('Hello')))
    await renderer.finish()
    rows = _surface_rows(surface)
    assert rows == ['Hello']

    # Opaque compaction without readable content is not expandable.
    opaque = CompactionPart(encrypted_content='blob', provider_name='openai')
    await renderer.on_stream_event(_end_event(handler='native', reason='context_overflow', part=opaque))
    before_toggle = _surface_rows(surface)
    assert before_toggle[-1] == '● Compacted 12 messages down to 4 (native, context overflow)'
    surface.transcript.toggle_details()
    assert _surface_rows(surface) == before_toggle
    surface.transcript.toggle_details()

    # Provider-streamed CompactionPart renders on PartEndEvent; empty part is ignored.
    before_empty = _surface_rows(surface)
    await renderer.on_stream_event(PartStartEvent(index=0, part=CompactionPart()))
    await renderer.on_stream_event(PartEndEvent(index=0, part=CompactionPart()))
    assert _surface_rows(surface) == before_empty
    await renderer.on_stream_event(
        PartEndEvent(index=1, part=CompactionPart(content='Provider summary', provider_name='anthropic'))
    )
    assert '● Compacted history (native, anthropic) · ctrl+o to expand' in _surface_rows(surface)[-1]

    # Pending compaction rows are cleared by tool calls, standalone renderables, finish(), and abort()
    # on both full and compact stream renderers.
    for renderer_cls in (StreamRenderer, CompactStreamRenderer):
        s = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
        c = Console(file=s, force_terminal=True, color_system='truecolor', width=100)
        r = renderer_cls(c, stop_loading=lambda: None, smooth=False)

        await r.on_stream_event(_start_event('threshold'))
        await r.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('read_file', {'path': 'a.py'})))
        assert not any('Compacting history' in line for line in _surface_rows(s))

        await r.on_stream_event(_start_event('threshold'))
        await r.print_renderable(Text('standalone'))
        assert not any('Compacting history' in line for line in _surface_rows(s))

        await r.on_stream_event(_start_event('threshold'))
        await r.finish()
        assert not any('Compacting history' in line for line in _surface_rows(s))

        await r.on_stream_event(_start_event('threshold'))
        await r.abort()
        assert not any('Compacting history' in line for line in _surface_rows(s))

    # Non-TTY plain console prints start and completion lines without expand hints.
    plain_out = io.StringIO()
    plain_console = Console(file=plain_out, width=100)
    plain_renderer = StreamRenderer(plain_console, stop_loading=lambda: None, smooth=False)
    await plain_renderer.on_stream_event(_start_event('threshold'))
    await plain_renderer.on_stream_event(_end_event(handler='summarizing', reason='threshold'))
    plain = Text.from_ansi(plain_out.getvalue()).plain
    assert '○ Compacting history (threshold)...' in plain
    assert '● Compacted 12 messages down to 4 (summary, threshold)' in plain
    assert 'ctrl+o' not in plain


async def test_compact_renderer_and_web_history_agree_on_compaction_markers() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content='Kept auth refactor details'), UserPromptPart('continue')]),
        ModelResponse(
            parts=[
                CompactionPart(content='Provider recap', provider_name='anthropic'),
                CompactionPart(),
                TextPart('Continuing now.'),
            ]
        ),
    ]

    surface = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=100)
    renderer = CompactStreamRenderer(console, stop_loading=lambda: None, smooth=False)
    await render_history(messages, console=console, renderer=renderer)
    collapsed = _surface_rows(surface)

    web_compactions = [
        entry for entry in history_entries(messages) if isinstance(entry, Item) and entry.kind == 'compaction'
    ]
    assert [(item.name, item.text, item.state) for item in web_compactions] == [
        ('Compacted history (summary)', 'Kept auth refactor details', 'done'),
        ('Compacted history (native, anthropic)', 'Provider recap', 'done'),
    ]
    for item in web_compactions:
        assert any(f'● {item.name} · ctrl+o to expand' == row for row in collapsed)

    assert surface.transcript.toggle_details() is True
    expanded = '\n'.join(_surface_rows(surface))
    assert 'Kept auth refactor details' in expanded
    assert 'Provider recap' in expanded


async def test_compact_renderer_live_auto_compaction_flushes_segment() -> None:
    surface = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=100)
    renderer = CompactStreamRenderer(console, stop_loading=lambda: None, smooth=False)

    await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('read_file', {'path': 'a.py'}, 'c1')))
    await renderer.on_stream_event(_start_event('context_overflow'))
    await renderer.on_stream_event(_end_event(handler='summarizing', reason='context_overflow'))
    await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('read_file', {'path': 'b.py'}, 'c2')))
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('Done.')))
    await renderer.finish()

    rows = _surface_rows(surface)
    marker = rows.index('● Compacted 12 messages down to 4 (summary, context overflow) · ctrl+o to expand')
    explored = [i for i, row in enumerate(rows) if 'Explored 1 file' in row]
    assert len(explored) == 2 and explored[0] < marker < explored[1]
    assert rows[-1] == 'Done.'


def test_web_compaction_summaries_are_capped_like_task_reports() -> None:
    long = 'x' * (RESULT_CHARS + 50)
    [entry] = [
        e for e in history_entries([ModelRequest(parts=[CompactionPart(content=long)])]) if e.kind == 'compaction'
    ]
    assert entry.text.startswith('x' * RESULT_CHARS) and entry.text.endswith('\n… 50 more characters')
    [done] = EventTranslator().translate(PartEndEvent(index=0, part=CompactionPart(content=long)))
    assert isinstance(done, ItemAdded) and done.item.text == entry.text


def test_web_event_translator_and_item_log_handle_compaction_lifecycle() -> None:
    translator = EventTranslator()
    log = ItemLog()

    # Cancelled start emits nothing.
    assert translator.translate(_start_event(cancelled=True)) == []

    # Normal start -> end updates the same item in place.
    start_msgs = translator.translate(_start_event('threshold'))
    assert start_msgs == [
        ItemAdded(item=Item(id='live1', kind='compaction', name='Compacting history (threshold)...', state='running'))
    ]
    for msg in start_msgs:
        log.apply(msg)
    assert log.items['live1'].state == 'running'

    end_msgs = translator.translate(_end_event(handler='summarizing', reason='threshold'))
    assert end_msgs == [
        CompactionDone(
            id='live1',
            name='Compacted 12 messages down to 4 (summary, threshold)',
            text='## Summary\n- Kept key decisions',
        )
    ]
    for msg in end_msgs:
        log.apply(msg)
    assert log.items['live1'].name == 'Compacted 12 messages down to 4 (summary, threshold)'
    assert log.items['live1'].text == '## Summary\n- Kept key decisions'
    assert log.items['live1'].state == 'done'

    # Skipped start followed by a second start emits CompactionSkipped for the first and adds the second.
    first_start = translator.translate(_start_event('threshold'))
    assert len(first_start) == 1 and isinstance(first_start[0], ItemAdded)
    first_id = first_start[0].item.id
    log.apply(first_start[0])
    second_start = translator.translate(_start_event('context_overflow'))
    assert len(second_start) == 2 and second_start[0] == CompactionSkipped(id=first_id)
    assert isinstance(second_start[1], ItemAdded) and second_start[1].item.state == 'running'
    for msg in second_start:
        log.apply(msg)
    assert first_id not in log.items and second_start[1].item.id in log.items

    # Skipped start followed by normal text emits CompactionSkipped and removes the temporary item from ItemLog.
    skipped_start = translator.translate(_start_event('threshold'))
    assert len(skipped_start) == 2 and isinstance(skipped_start[1], ItemAdded)
    skipped_id = skipped_start[1].item.id
    for msg in skipped_start:
        log.apply(msg)
    log.apply(skipped_start[0])
    follow_up = translator.translate(PartStartEvent(index=0, part=TextPart('Hi')))
    assert follow_up[0] == CompactionSkipped(id=skipped_id)
    for msg in follow_up:
        log.apply(msg)
    assert skipped_id not in log.items

    # Skipped start followed by a tool call also emits CompactionSkipped.
    skipped_start_2 = translator.translate(_start_event('threshold'))
    assert isinstance(skipped_start_2[0], ItemAdded)
    skipped_id_2 = skipped_start_2[0].item.id
    tool_follow = translator.translate(FunctionToolCallEvent(part=ToolCallPart('shell', {'command': 'ls'}, 't1')))
    assert tool_follow[0] == CompactionSkipped(id=skipped_id_2)

    # Standalone CompactionEndEvent without start and provider-streamed PartEndEvent(CompactionPart).
    standalone = translator.translate(
        _end_event(
            handler='native',
            reason='manual',
            part=CompactionPart(content='Native summary', provider_name='anthropic'),
        )
    )
    assert len(standalone) == 1 and isinstance(standalone[0], ItemAdded)
    assert standalone[0].item.name == 'Compacted 12 messages down to 4 (native, manual)'

    assert translator.translate(PartEndEvent(index=0, part=CompactionPart())) == []
    streamed = translator.translate(
        PartEndEvent(index=1, part=CompactionPart(content='Streamed recap', provider_name='anthropic'))
    )
    assert len(streamed) == 1 and isinstance(streamed[0], ItemAdded)
    assert streamed[0].item.name == 'Compacted history (native, anthropic)'
    assert streamed[0].item.text == 'Streamed recap'
    translator.reset()


@pytest.mark.moves_cache_prefix(reason='compaction intentionally replaces history prefix')
async def test_auto_compaction_end_to_end_renders_in_terminal_and_web() -> None:
    """Real `CompactionThreshold` + `SummarizingCompaction` emits compaction events rendered by both surfaces."""
    events: list[AgentStreamEvent] = []
    surface = PromptSurface(output=io.StringIO(), size=lambda: (120, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=120)
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)
    translator = EventTranslator()
    web_log = ItemLog()

    async def handle_events(_ctx: object, stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)
            await renderer.on_stream_event(event)
            for message in translator.translate(event):
                web_log.apply(message)

    summarizer = SummarizingCompaction(
        model=TestModel(call_tools=[], custom_output_text='Auto summary of turns 1 and 2'),
        keep_messages=2,
    )
    agent = Agent(
        TestModel(call_tools=[], custom_output_text='final reply'),
        capabilities=[CompactionThreshold(tokens=1), summarizer],
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('first ' * 50)]),
        ModelResponse(parts=[TextPart('reply one ' * 50)]),
        ModelRequest(parts=[UserPromptPart('second ' * 50)]),
        ModelResponse(parts=[TextPart('reply two ' * 50)]),
    ]
    await agent.run('third prompt', message_history=history, event_stream_handler=handle_events)
    await renderer.finish()

    assert any(isinstance(event, CompactionStartEvent) for event in events)
    assert any(isinstance(event, CompactionEndEvent) for event in events)
    rows = _surface_rows(surface, width=120)
    assert any('(summary, threshold) · ctrl+o to expand' in row for row in rows)
    compactions = [item for item in web_log.items.values() if item.kind == 'compaction']
    assert len(compactions) == 1
    assert '(summary, threshold)' in compactions[0].name
    assert 'Auto summary of turns 1 and 2' in compactions[0].text

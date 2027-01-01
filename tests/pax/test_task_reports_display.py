"""Background task reports delivered to the model are shown in terminal, compact, resumed, and web transcripts.

Unit tests for local terminal rendering, history replay, and web protocol translation with no real model requests, so
no VCR cassettes are used.
"""

import io

from rich.console import Console
from rich.text import Text

from pydantic_ai.messages import (
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai_harness.sub_agents import DelegationOutcome, DelegationTask, TaskOutputPart
from pydantic_ai_pax.builtin_plugins.web.protocol import EventTranslator, Item, ItemLog, history_entries
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering.compact_renderer import CompactStreamRenderer
from pydantic_ai_pax.ui.rendering.history import render_history, turn_starts
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer, render_markdown
from pydantic_ai_pax.ui.rendering.task_reports import (
    TaskReports,
    task_report_agent,
    task_report_label,
    task_report_outcome,
)


def _report_record(
    *,
    task_id: str = 'abcd1234' + '0' * 24,
    agent_name: str = 'self',
    outcome: DelegationOutcome = 'cancelled',
    output: str = 'Execution interrupted by process exit. Inspect effects before resuming.',
) -> DelegationTask:
    return DelegationTask(
        id=task_id,
        agent_name=agent_name,
        prompt='investigate',
        conversation_id='conv-1',
        status='finished',
        outcome=outcome,
        output=output,
        background=True,
    )


def _surface_rows(surface: PromptSurface, *, width: int = 120) -> list[str]:
    rows = [Text.from_ansi(row).plain for row in surface.transcript.frame(width=width, height=200).rows]
    while rows and not rows[-1]:
        rows.pop()
    return rows


def test_task_report_labels_and_outcomes() -> None:
    assert task_report_agent('self') == 'general-purpose'
    assert task_report_agent('Explore') == 'Explore'

    done = _report_record(agent_name='Explore', outcome='ok', output='Found it').report()
    failed = _report_record(outcome='failed', output='Boom').report()
    cancelled = _report_record(outcome='cancelled').report()

    assert task_report_outcome(done) == 'done'
    assert task_report_outcome(failed) == 'failed'
    assert task_report_outcome(cancelled) == 'cancelled'
    assert task_report_label(done) == 'Explore [abcd1234] · done'
    assert task_report_label(failed) == 'general-purpose [abcd1234] · failed'


async def test_enqueued_task_reports_render_before_model_reply_in_full_and_compact_modes() -> None:
    record = _report_record(
        outcome='cancelled',
        output='Execution interrupted by process exit.\nInspect effects before resuming.',
    )
    enqueued = EnqueuedMessagesEvent(messages=(ModelRequest(parts=[record.report()]),), enqueue_id='eq-1')

    for cls in (StreamRenderer, CompactStreamRenderer):
        surface = PromptSurface(output=io.StringIO(), size=lambda: (120, 30))
        console = Console(file=surface, force_terminal=True, color_system='truecolor', width=120)
        renderer = cls(console, stop_loading=lambda: None, smooth=False)
        await renderer.on_stream_event(enqueued)
        await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('I see the cancelled task.')))
        await renderer.finish()

        collapsed = '\n'.join(_surface_rows(surface, width=140))
        assert 'general-purpose [abcd1234] · cancelled: Execution interrupted by process exit.' in collapsed
        assert 'ctrl+o to expand' in collapsed
        assert collapsed.index('Execution interrupted by process exit.') < collapsed.index('I see the cancelled task.')

        # Narrow widths truncate before the expand hint, and very narrow widths drop the hint cleanly.
        narrow = _surface_rows(surface, width=42)[0]
        assert narrow.endswith('· ctrl+o to expand')
        tiny = _surface_rows(surface, width=20)[0]
        assert 'ctrl+o' not in tiny

        surface.transcript.toggle_details()
        expanded = '\n'.join(_surface_rows(surface))
        assert 'Inspect effects before resuming.' in expanded


async def test_empty_and_single_line_task_reports_render_cleanly() -> None:
    empty = _report_record(task_id='1111aaaa' + '0' * 24, outcome='ok', output='').report()
    short = _report_record(task_id='2222bbbb' + '0' * 24, outcome='failed', output='429 rate limited').report()
    long_single_line = _report_record(task_id='3333cccc' + '0' * 24, outcome='ok', output='x' * 250).report()
    surface = PromptSurface(output=io.StringIO(), size=lambda: (120, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=120)
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)

    await renderer.on_stream_event(
        EnqueuedMessagesEvent(messages=(ModelRequest(parts=[empty, short, long_single_line]),), enqueue_id='e')
    )
    await renderer.finish()
    rows = _surface_rows(surface, width=300)
    assert rows[0] == '● general-purpose [1111aaaa] · done'
    assert rows[1] == ''
    assert rows[2] == '● general-purpose [2222bbbb] · failed: 429 rate limited'
    assert 'ctrl+o' not in rows[2]
    assert rows[3] == ''
    assert rows[4].startswith('● general-purpose [3333cccc] · done: ')
    assert rows[4].endswith('· ctrl+o to expand')


async def test_resumed_history_renders_delivered_task_reports_without_counting_as_user_turn() -> None:
    record = _report_record(outcome='ok', output='Found 3 matches in auth.py\nDetails on line 42')
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('start')], run_id='r1'),
        ModelResponse(parts=[TextPart('launched')], run_id='r1'),
        ModelRequest(parts=[record.report()], run_id='r2'),
        ModelResponse(parts=[TextPart('summarized')], run_id='r2'),
    ]
    assert len(turn_starts(messages)) == 1

    output = io.StringIO()
    console = Console(file=output, width=120)
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)
    await render_history(messages, console=console, renderer=renderer)
    plain = Text.from_ansi(output.getvalue()).plain
    assert 'general-purpose [abcd1234] · done: Found 3 matches in auth.py' in plain
    assert plain.index('Found 3 matches in auth.py') < plain.index('summarized')


def test_web_protocol_shows_task_reports_live_and_from_history_without_user_kind() -> None:
    failed = _report_record(outcome='failed', output='ModelQuotaExceededError: usage limit reached').report()
    cancelled = _report_record(task_id='bbbb2222' + '0' * 24, outcome='cancelled').report()
    done = _report_record(
        task_id='cccc3333' + '0' * 24, agent_name='Explore', outcome='ok', output='All clear'
    ).report()
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('go')], run_id='r1'),
        ModelResponse(parts=[TextPart('started')], run_id='r1'),
        ModelRequest(parts=[failed, cancelled, done], run_id='r2'),
        ModelResponse(parts=[TextPart('noted')], run_id='r2'),
    ]

    entries = history_entries(messages)
    assert [e.text for e in entries if isinstance(e, Item) and e.kind == 'user'] == ['go']
    reports = [e for e in entries if isinstance(e, Item) and e.kind == 'task_report']
    assert [(r.name, r.state) for r in reports] == [
        ('general-purpose [abcd1234] · failed', 'error'),
        ('general-purpose [bbbb2222] · cancelled', 'interrupted'),
        ('Explore [cccc3333] · done', 'done'),
    ]
    assert 'ModelQuotaExceededError' in reports[0].text

    translator = EventTranslator()
    log = ItemLog()
    enqueued = EnqueuedMessagesEvent(
        messages=(ModelRequest(parts=[failed]), ModelResponse(parts=[TextPart('ignored')])),
        enqueue_id='eq-2',
    )
    translated = translator.translate(enqueued)
    assert len(translated) == 1
    for msg in translated:
        log.apply(msg)
    live_reports = [item for item in log.items.values() if item.kind == 'task_report']
    assert len(live_reports) == 1
    assert live_reports[0].name == reports[0].name
    assert live_reports[0].text == reports[0].text
    assert live_reports[0].state == 'error'


def _live_console() -> tuple[Console, PromptSurface]:
    surface = PromptSurface(output=io.StringIO(), size=lambda: (160, 50))
    return Console(file=surface, force_terminal=True, color_system='truecolor', width=160), surface


def _failure_report(
    task_id: str, *, outcome: DelegationOutcome = 'failed', output: str = 'Out of quota.\nDetails: raw'
) -> TaskOutputPart:
    return DelegationTask(
        id=task_id * 32,
        agent_name='worker',
        prompt='inspect',
        conversation_id='root',
        status='finished',
        outcome=outcome,
        output=output,
    ).report()


async def test_identical_failure_reports_read_together_share_a_row_in_a_resumed_transcript() -> None:
    console, surface = _live_console()
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[_failure_report('1'), _failure_report('4', output='Timed out.')]),
        ModelRequest(parts=[_failure_report('2', output='Out of quota.\nDetails: other'), _failure_report('3')]),
        ModelRequest(
            parts=[_failure_report('a', output='Invalid:\nname'), _failure_report('b', output='Invalid:\nage')]
        ),
        ModelResponse(parts=[ToolCallPart('look', {})]),
        ModelRequest(parts=[_failure_report('5', output='Timed out.')]),
        ModelRequest(parts=[UserPromptPart('again'), _failure_report('6', output='Timed out.')]),
        ModelResponse(parts=[TextPart('noted')]),
        ModelRequest(
            parts=[_failure_report('7', outcome='ok', output='Same'), _failure_report('8', outcome='ok', output='Same')]
        ),
        ModelRequest(parts=[_failure_report(i, outcome='cancelled', output='Stopped') for i in '9c']),
    ]
    await render_history(messages, console=console, renderer=renderer)
    assert [row for row in _surface_rows(surface, width=160) if '·' in row] == [
        '● 3 sub-agents · failed: Out of quota. · ctrl+o to expand',
        '● worker [44444444] · failed: Timed out.',
        '● worker [aaaaaaaa] · failed: Invalid: name · ctrl+o to expand',
        '● worker [bbbbbbbb] · failed: Invalid: age · ctrl+o to expand',
        '● worker [55555555] · failed: Timed out.',
        '● worker [66666666] · failed: Timed out.',
        '● worker [77777777] · done: Same',
        '● worker [88888888] · done: Same',
        '● worker [99999999] · cancelled: Stopped',
        '● worker [cccccccc] · cancelled: Stopped',
    ]


def test_a_report_row_the_transcript_dropped_or_printed_is_followed_by_a_new_one() -> None:
    console, surface = _live_console()
    surface.transcript.max_chars = 110
    reports = TaskReports()
    reports.print(console, _failure_report('1'), render_markdown=render_markdown)
    console.print('x' * 80)
    reports.print(console, _failure_report('2'), render_markdown=render_markdown)
    assert _surface_rows(surface, width=160)[-1].startswith('● worker [22222222] · failed: Out of quota.')
    surface.transcript.mark_printed()
    reports.print(console, _failure_report('3'), render_markdown=render_markdown)
    assert _surface_rows(surface, width=160)[-1].startswith('● worker [33333333] · failed: Out of quota.')

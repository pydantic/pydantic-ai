"""Background task reports delivered to the model are shown in terminal, compact, resumed, and web transcripts."""

import io
from pathlib import Path

from pydantic import TypeAdapter
from rich.console import Console
from rich.text import Text

from pydantic_ai.messages import (
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartStartEvent,
    TextPart,
    UserPromptPart,
)
from pydantic_ai_harness.sub_agents import DelegationOutcome, DelegationTask
from pydantic_ai_pax.builtin_plugins.web.protocol import EventTranslator, Item, ItemLog, history_entries
from pydantic_ai_pax.runtime.tasks import Tasks
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering.compact_renderer import CompactStreamRenderer
from pydantic_ai_pax.ui.rendering.history import render_history, turn_starts
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer
from pydantic_ai_pax.ui.rendering.task_reports import task_report_agent, task_report_label, task_report_outcome

_TASK_ADAPTER = TypeAdapter(DelegationTask)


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
    empty = _report_record(outcome='ok', output='').report()
    short = _report_record(outcome='failed', output='429 rate limited').report()
    surface = PromptSurface(output=io.StringIO(), size=lambda: (120, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=120)
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)

    await renderer.on_stream_event(
        EnqueuedMessagesEvent(messages=(ModelRequest(parts=[empty, short]),), enqueue_id='e')
    )
    await renderer.finish()
    rows = _surface_rows(surface)
    assert rows[0] == '● general-purpose [abcd1234] · done'
    assert rows[1] == ''
    assert rows[2] == '● general-purpose [abcd1234] · failed: 429 rate limited'
    assert 'ctrl+o' not in rows[2]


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


async def test_wake_if_waiting_wakes_for_pending_exit_cancelled_delegation_reports(tmp_path: Path) -> None:
    """After a process kill leaves a running background task, restart settles it and wakes promptly."""
    owner_dir = tmp_path / 'tasks'
    owner_dir.mkdir(parents=True)
    dead_record = DelegationTask(
        id='dead1234' + '0' * 24,
        agent_name='self',
        prompt='background work',
        conversation_id='conv-restart',
        status='running',
        background=True,
        owner_pid=999_999_999,
    )
    # Write directly to disk as a SIGKILL'd process leaves it (without graceful `_drain`).
    (owner_dir / f'{dead_record.id}.json').write_bytes(_TASK_ADAPTER.dump_json(dead_record))

    editor_wokes = 0
    session_wokes = 0

    def wake_editor() -> None:
        nonlocal editor_wokes
        editor_wokes += 1

    def wake_session() -> None:
        nonlocal session_wokes
        session_wokes += 1

    active_id = 'other-conv'
    tasks = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: active_id,
        directory=owner_dir,
        can_wake=lambda: True,
        wake_session=wake_session,
    )
    async with tasks.router.opened(view=tasks):
        settled = tasks.owner.records[dead_record.id]
        assert settled.status == 'finished' and settled.outcome == 'cancelled'
        assert 'Execution interrupted by process exit' in settled.output
        assert editor_wokes == 0 and session_wokes == 0

        # Switching to the resumed conversation without an editor wakes via `wake_session` (web/served mode).
        active_id = 'conv-restart'
        tasks.wake_if_waiting()
        assert session_wokes == 1 and editor_wokes == 0

        # With an attached terminal editor, `wake_if_waiting` wakes the editor directly.
        tasks.wake = wake_editor
        tasks.wake_if_waiting()
        assert editor_wokes == 1

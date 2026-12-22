"""The task panel's theme roles and available action hints.

Not VCR tests: they render local task-panel state with `FunctionModel` and make no provider request.
"""

import io
import sys
import time
from datetime import UTC, datetime
from typing import Literal

import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai_harness.background_tools import RunningCalls
from pydantic_ai_harness.sub_agents import DelegationTaskEvent
from pydantic_ai_pax.runtime.tasks import TOOL_HINT_DELAY, Tasks
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.duration import format_duration
from tests.pax.live_tools import live_tools, tasks_with
from tests.pax.test_tasks import task


@pytest.mark.parametrize('palette', ['default', theme.names()[1]])
@pytest.mark.parametrize('background', [False, True])
def test_selected_theme_and_available_background_action(palette: str, background: bool) -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    record = task()
    record.background, record.backgroundable = background, True
    ui.owner.records[record.id] = record
    with theme.use(lambda: palette):
        rows = ui.rows('*')
        accent, muted = theme.sgr(theme.ACCENT), theme.sgr(theme.MUTED)
        mode = 'background' if background else 'foreground'
        assert rows[0].startswith(accent + '* ' + theme.sgr(theme.INFO) + 'worker ')
        assert f'{muted}[{record.id[:8]}] 0s · {mode} · {accent}starting' in rows[0]
        assert theme.sgr(theme.ACCENT) + '/tasks' in rows[-1]
        assert ('Ctrl+B' in rows[-1]) is (not background)


@pytest.mark.parametrize(('outcome', 'role'), [('failed', theme.ERROR), ('cancelled', theme.WARNING)])
def test_unsuccessful_outcomes_use_their_own_colour(outcome: Literal['failed', 'cancelled'], role: str) -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    record = task()
    record.status, record.outcome, record.finished_at = 'finished', outcome, time.time()
    ui.owner.records[record.id] = record
    with theme.use(lambda: theme.names()[1]):
        assert theme.sgr(role) + outcome in ui.rows('*')[0]


def test_start_row_is_styled_like_a_tool_call() -> None:
    from pydantic_ai_harness.sub_agents import DelegationStartedEvent
    from pydantic_ai_pax.runtime.tasks import task_row

    event = DelegationStartedEvent(
        agent_name='self', task='count\nthe files', truncated=False, inherits_tools=True, model=None
    )
    event.task_id = 'abcdef0123'
    row = task_row(event)
    assert row is not None
    assert row.plain == '● general-purpose [abcdef01] count the files'
    with_model = task_row(event, model_name='child-model')
    assert with_model is not None
    assert with_model.plain == '● general-purpose [abcdef01] · child-model count the files'
    assert with_model.spans[-1].style == theme.color(theme.MUTED)
    hidden = task_row(event, model_name='child-model', show_model=False)
    assert hidden is not None and hidden.plain == row.plain
    assert row.no_wrap and row.overflow == 'ellipsis'
    assert [(row.plain[span.start : span.end], span.style) for span in row.spans] == [
        ('general-purpose', theme.color(theme.ACCENT)),
        (' [abcdef01] count the files', theme.color(theme.MUTED)),
    ]


@pytest.mark.parametrize('activity', ['running: run_code', 'tool: run_code'])
def test_panel_shows_the_tool_name_without_a_prefix(activity: str) -> None:
    from pydantic_ai_pax.ui.rendering.status import Status

    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    record = task()
    ui.owner.records[record.id] = record
    ui.progress[record.id] = Status(activity=activity)
    row = ui.rows('*')[0]
    assert f'{theme.sgr(theme.ACCENT)}run_code' in row
    assert 'running:' not in row and 'tool:' not in row


def test_non_backgroundable_foreground_task_has_no_background_hint() -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    record = task()
    record.backgroundable = False
    ui.owner.records[record.id] = record
    assert '/tasks' in ui.rows('*')[-1]
    assert 'Ctrl+B' not in ui.rows('*')[-1]


async def test_completed_task_hint_has_no_background_action() -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    record = task()
    record.status, record.outcome, record.background = 'finished', 'ok', True
    record.finished_at = time.time()
    ui.owner.records[record.id] = record
    await ui.observe(DelegationTaskEvent(task=record))
    assert '/tasks' in ui.rows('*')[-1]
    assert 'Ctrl+B' not in ui.rows('*')[-1]


@pytest.mark.parametrize(
    ('seconds', 'expected'),
    [
        (-5, '0s'),
        (0, '0s'),
        (42, '42s'),
        (59, '59s'),
        (60, '1m'),
        (99, '1m 39s'),
        (100, '1m 40s'),
        (192, '3m 12s'),
        (3599, '59m 59s'),
        (3600, '1h'),
        (7448, '2h 4m 8s'),
        (86399, '23h 59m 59s'),
        (86400, '1d'),
        (100000, '1d 3h 46m'),
        (100201, '1d 3h 50m'),
        (2591999, '29d 23h 59m'),
    ],
)
def test_humane_duration_boundaries(seconds: float, expected: str) -> None:
    assert format_duration(seconds, started_at=0) == expected
    assert len(expected.split()) <= 3
    if 'd' in expected:
        assert 's' not in expected


@pytest.mark.parametrize('days', [30, 31, 365])
def test_old_duration_shows_the_actual_local_start_date(days: int) -> None:
    start = datetime(2026, 1, 2, 12, tzinfo=UTC).timestamp()
    expected = datetime.fromtimestamp(start).strftime('%b %d')
    assert format_duration(days * 86400, started_at=start) == expected


@pytest.mark.skipif(sys.platform == 'win32', reason='time.tzset is unavailable on Windows')
@pytest.mark.parametrize(
    ('timezone', 'start_hour', 'local_day'),
    [('UTC0', 12, 2), ('UTC-14', 12, 3), ('UTC12', 0, 1)],
)
def test_old_duration_uses_the_local_date_across_day_boundaries(
    monkeypatch: pytest.MonkeyPatch, timezone: str, start_hour: int, local_day: int
) -> None:
    start = datetime(2026, 1, 2, start_hour, tzinfo=UTC).timestamp()
    expected = datetime(2026, 1, local_day).strftime('%b %d')
    try:
        with monkeypatch.context() as environment:
            environment.setenv('TZ', timezone)
            time.tzset()
            assert format_duration(30 * 86400, started_at=start) == expected
    finally:
        time.tzset()


def test_completed_duration_freezes_but_panel_expiry_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    start = datetime(2026, 1, 2, 12, tzinfo=UTC).timestamp()
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)
    record = task()
    record.started_at = start
    record.finished_at = start + 192
    record.status, record.outcome = 'finished', 'failed'
    ui.owner.records[record.id] = record
    monkeypatch.setattr('pydantic_ai_pax.runtime.tasks.time.time', lambda: start + 200)
    assert '3m 12s' in ui.rows('*')[0]
    monkeypatch.setattr('pydantic_ai_pax.runtime.tasks.time.time', lambda: start + 220)
    assert '3m 12s' in ui.rows('*')[0]
    monkeypatch.setattr('pydantic_ai_pax.runtime.tasks.time.time', lambda: start + 223)
    assert ui.rows('*') == ()


async def test_panel_rows_and_hint_for_foreground_and_backgrounded_tools() -> None:
    now = [0.0]
    calls = RunningCalls()
    ui, _ = tasks_with(calls, clock=lambda: now[0])

    with theme.use(lambda: 'default'):
        async with live_tools(('call1234abcd', 'run_command'), calls=calls):
            # First observation records first-seen timestamp; advancing past `TOOL_HINT_DELAY` shows the hint.
            assert ui.rows('*') == ()
            now[0] += TOOL_HINT_DELAY

            # Single foreground tool, no tasks: shows Ctrl+B hint naming the tool.
            rows = ui.rows('*')
            assert len(rows) == 1
            assert 'Ctrl+B' in rows[0] and 'run_command' in rows[0]
            assert '/tasks' not in rows[0]

            # Two foreground tools, no tasks: one live progress row per tool plus a generic Ctrl+B hint row.
            async with live_tools(('call5678efgh', 'run_code'), calls=calls):
                ui.rows('*')
                now[0] += TOOL_HINT_DELAY
                rows2 = ui.rows('*')
                assert len(rows2) == 3
                assert 'run_command' in rows2[0] and 'run_code' in rows2[1]
                assert 'Ctrl+B' in rows2[-1] and 'background' in rows2[-1]
                assert 'run_command' not in rows2[-1]

            # Backgrounded tool shows a status row; when no foreground work remains, Ctrl+B hint disappears.
            assert ui.promote() == 'Moved `run_command` to background.'
            rows_bg = ui.rows('*')
            assert len(rows_bg) == 1
            assert 'run_command' in rows_bg[0] and 'call1234' in rows_bg[0] and 'background' in rows_bg[0]
            assert 'Ctrl+B' not in rows_bg[0]

            # Background delegated task + foreground tool: `/tasks inspect · Ctrl+B background`.
            record = task()
            record.background = True
            ui.owner.records[record.id] = record
            async with live_tools(('call9999xxxx', 'run_code'), calls=calls):
                ui.rows('*')
                now[0] += TOOL_HINT_DELAY
                rows_mixed = ui.rows('*')
                assert '/tasks' in rows_mixed[-1] and 'Ctrl+B' in rows_mixed[-1]


async def test_panel_hint_waits_for_delay_threshold_without_blocking_ctrl_b() -> None:
    """The live panel tracks first-seen per invocation using Pax's clock while Ctrl+B stays immediate."""
    now = [100.0]
    calls = RunningCalls()
    ui, _ = tasks_with(calls, clock=lambda: now[0])

    with theme.use(lambda: 'default'):
        async with live_tools(('call_fast_1', 'run_command'), calls=calls):
            # Under `TOOL_HINT_DELAY` (1.5s): no hint row appears, preventing flicker for quick tools.
            assert ui.rows('*') == ()
            now[0] = 100.0 + TOOL_HINT_DELAY - 0.1
            assert ui.rows('*') == ()

            # Even with a background delegated task present, the Ctrl+B hint stays hidden until the threshold passes.
            bg_task = task()
            bg_task.background = True
            ui.owner.records[bg_task.id] = bg_task
            assert 'Ctrl+B' not in ui.rows('*')[-1]

            # At `TOOL_HINT_DELAY`: hint appears both alongside tasks and standalone.
            now[0] = 100.0 + TOOL_HINT_DELAY
            assert 'Ctrl+B' in ui.rows('*')[-1]
            ui.owner.records.clear()
            standalone_rows = ui.rows('*')
            assert len(standalone_rows) == 1
            assert 'Ctrl+B' in standalone_rows[0] and 'run_command' in standalone_rows[0]

        # A new real invocation reusing the same `call_id` starts a fresh delay timer after the old invocation clears.
        async with live_tools(('call_fast_1', 'run_command'), calls=calls):
            now[0] = 200.0
            assert ui.rows('*') == ()
            # Pressing Ctrl+B itself works immediately even before `TOOL_HINT_DELAY` elapses.
            assert ui.promote() == 'Moved `run_command` to background.'
            assert [c.call_id for c in calls.live() if c.backgrounded] == ['call_fast_1']


async def test_background_tool_panel_row_counts_total_elapsed_without_mutating_state() -> None:
    """Backgrounded tool rows count total run time (foreground + background) and never mutate tracking during paint."""
    now = [100.0]
    calls = RunningCalls()
    ui, _ = tasks_with(calls, clock=lambda: now[0])
    async with live_tools(('call1234abcd', 'shell'), calls=calls):
        # First seen in the foreground at t=100, backgrounded after 2m (t=220), painted 1m later (t=280) -> 3m total.
        ui.rows('*')
        now[0] = 220.0
        assert ui.promote() == 'Moved `shell` to background.'
        now[0] = 280.0
        rows = ui.rows('*')
        assert [Text.from_ansi(row).plain for row in rows] == ['* shell [call1234] 3m · background']

    # Painting a call that was backgrounded directly on `RunningCalls` omits elapsed time and creates no record.
    calls2 = RunningCalls()
    ui2, _ = tasks_with(calls2, clock=lambda: now[0])
    async with live_tools(('call9999zzzz', 'grep'), calls=calls2):
        [call] = calls2.live()
        assert calls2.background(call)
        rows2 = ui2.rows('*')
        assert [Text.from_ansi(row).plain for row in rows2] == ['* grep [call9999] · background']
        assert not ui2.is_tool('call9999zzzz')


def test_panel_surfaces_stuck_undelivered_reports_without_flashing_normal_ones() -> None:
    """Only root reports left undelivered past the recent-finish window warn, until delivered.

    Not a VCR test: renders the live panel from local task records without model calls.
    """
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)

    # A just-finished root background report is still on the normal delivery path, so it must not flash a warning.
    fresh = task(task_id='1' * 32)
    fresh.background, fresh.status, fresh.outcome = True, 'finished', 'ok'
    fresh.finished_at = time.time()
    ui.owner.records[fresh.id] = fresh
    assert not any('undelivered' in row for row in ui.rows('*'))
    # Switching to the conversation wakes it to deliver the waiting report.
    wakes: list[None] = []
    ui.wake = lambda: wakes.append(None)
    ui.wake_if_waiting()
    assert wakes == [None]

    # A finished grandchild whose parent is still running is waiting on its parent, not stuck or undelivered.
    running_parent = task(task_id='2' * 32)
    running_parent.background, running_parent.status = True, 'running'
    child_of_running = task(task_id='3' * 32, parent_id=running_parent.id)
    child_of_running.background, child_of_running.status, child_of_running.outcome = True, 'finished', 'ok'
    child_of_running.finished_at = time.time() - 120
    ui.owner.records[running_parent.id] = running_parent
    ui.owner.records[child_of_running.id] = child_of_running
    assert not any('undelivered' in row for row in ui.rows('*'))

    # Once a root report stays undelivered past the 30s window, the panel warns until it is delivered.
    fresh.finished_at = time.time() - 120
    rows = ui.rows('*')
    assert any('1 undelivered task report' in row for row in rows)
    assert '/tasks' in rows[-1]

    # An orphan waits for its parent's resume, so it is marked in `/tasks` without adding a lasting panel warning.
    running_parent.status, running_parent.outcome, running_parent.delivered = 'finished', 'ok', True
    running_parent.finished_at = time.time() - 120
    assert any('1 undelivered task report' in row for row in ui.rows('*'))
    stuck = task(task_id='4' * 32)
    stuck.background, stuck.status, stuck.outcome = True, 'finished', 'ok'
    stuck.finished_at = time.time() - 120
    ui.owner.records[stuck.id] = stuck
    assert any('2 undelivered task reports' in row for row in ui.rows('*'))

    fresh.delivered = stuck.delivered = True
    assert ui.rows('*') == ()

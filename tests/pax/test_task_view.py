"""The live `/tasks` view: the sidebar, the selected task's transcript, and steering it.

Not VCR tests: they drive the local terminal UI with injected callbacks and make no provider request.
"""

import asyncio
import io
import time
from collections.abc import AsyncIterator, Callable, Sequence
from itertools import count
from pathlib import Path

import anyio
import anyio.lowlevel
import pytest
from inline_snapshot import snapshot
from rich.console import Console
from termflow.live import LiveApp

from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSource,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.background_tools import RunningCalls
from pydantic_ai_harness.sub_agents import DelegationOutcome, DelegationTask, ParentMessagePart, SavedTaskProblem
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.input_bindings import KEYBOARD_LABELS, KeyboardLabels
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TurnStart
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.tasks import BackgroundToolRecord, Tasks
from pydantic_ai_pax.ui.control_hints import keyboard_hints
from pydantic_ai_pax.ui.menus.task_view import (
    Action,
    TaskView,
    ToolRow,
    inspector_rows,
    open_tasks,
    perform,
    task_rows,
    tool_blocks,
    transcript_blocks,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.live_script import frame, press
from tests.pax.live_tools import bg_result_parts, live_tools

SIZE = (110, 26)


def tasks_ui() -> Tasks:
    return Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None)


_STARTS = count(1)
"""Start times in the order the tasks are made, whatever the clock's resolution."""


def task(
    letter: str = 'a', *, agent: str = 'worker', parent: str | None = None, outcome: DelegationOutcome | None = None
) -> DelegationTask:
    record = DelegationTask(
        id=letter * 32,
        parent_id=parent and parent * 32,
        agent_name=agent,
        prompt=f'inspect {letter}',
        conversation_id='root',
        started_at=float(next(_STARTS)),
    )
    if outcome is not None:
        record.status, record.outcome, record.finished_at = 'finished', outcome, time.time()
    return record


def marked(screen: str) -> str:
    """The sidebar line of the selected task."""
    return next(line for line in screen.splitlines() if '❯' in line)


class Driver:
    """A `TaskView` over real `Tasks`, with the actions it asks for recorded instead of run."""

    def __init__(
        self,
        *records: DelegationTask,
        size: tuple[int, int] = SIZE,
        error: str | None = None,
        history: Callable[[str], Sequence[ModelMessage]] | None = None,
    ) -> None:
        self.ui = tasks_ui()
        self.ui.owner.records = {record.id: record for record in records}
        self.acts: list[tuple[Action, str, str]] = []
        self.error = error
        self.view = TaskView(snapshot=lambda: task_rows(self.ui), act=self.act, size=lambda: size, history=history)
        self.view.app.running = True

    def act(self, action: Action, task_id: str, text: str) -> str:
        self.acts.append((action, task_id[0], text))
        if self.error is not None:
            raise ValueError(self.error)
        return f'{action} done'

    def press(self, *keys: str) -> str:
        """Press `keys`, typing the single characters among them, and return the next frame."""
        return press(self.view.app, *keys)

    def type(self, text: str) -> str:
        return self.press(*text)

    def screen(self, *, refresh: bool = False) -> str:
        """Draw a frame, first letting enough time pass for a new snapshot when `refresh`."""
        for _ in range(3 * refresh):
            frame(self.view.app, 0.1)
        return frame(self.view.app)


@pytest.mark.parametrize('keyboard', KEYBOARD_LABELS)
def test_task_hints_follow_state_and_dispatch_advertised_controls(keyboard: KeyboardLabels) -> None:
    running, finished = task('a'), task('b', outcome='ok')
    with keyboard_hints(lambda: keyboard):
        driver = Driver(running, finished, size=(160, 26))
    controls = driver.view.controls
    assert controls.hint('scroll').keys == ('pageup', 'pagedown')
    scroll_key_label = {
        'mac': 'Fn+↑/↓',
        'pc': 'PgUp/PgDn',
        'neutral': 'PgUp/PgDn (Fn+↑/↓)',
    }[keyboard]
    scroll_hint = f'{scroll_key_label} scroll'
    assert controls.hint('scroll').label == scroll_key_label
    assert controls.hint('scroll').render() == scroll_hint
    assert scroll_hint in driver.screen()
    assert 'Ctrl+B background' in driver.screen()
    assert 'Ctrl+R resume' not in driver.screen()
    driver.press(controls.hint('task-background').keys[0], controls.hint('task-stop').keys[0])
    assert driver.acts == [('background', 'a', ''), ('stop', 'a', '')]
    driver.press('down')
    assert 'Ctrl+B background' not in driver.screen()
    assert 'Ctrl+R resume' in driver.screen()
    driver.press(controls.hint('task-resume').keys[0])
    assert driver.acts[-1] == ('resume', 'b', '')
    assert not driver.view.app.running


def test_sidebar_shows_the_tree_and_the_transcript_follows_the_selection() -> None:
    parent, child, failed = task('a', agent='Explore'), task('b', parent='a'), task('c', agent='Plan', outcome='failed')
    failed.output, failed.resumable = 'the model refused', False
    driver = Driver(parent, child, failed)
    assert '❯   ⠋ worker bbbbbbbb' in driver.screen(), 'opens on the newest running task, indented under its parent'
    screen = driver.press('up')
    assert '❯ ⠋ Explore aaaaaaaa' in screen and '✗ Plan cccccccc' in screen
    assert 'Explore · aaaaaaaa · starting' in screen
    assert 'inspect a' in screen and '› Type to steer Explore, then Enter.' in screen
    assert 'Ctrl+B background - Ctrl+X stop - Esc close - ↑↓ tasks - PgUp/PgDn (Fn+↑/↓) scroll' in screen

    screen = driver.press('down', 'down', 'down')
    assert '❯ ✗ Plan cccccccc' in screen, 'the selection stops at the last task'
    assert 'Plan · cccccccc · failed' in screen
    assert 'failed: the model refused' in screen and 'inspect a' not in screen
    assert 'Plan cannot be resumed, so it takes no messages.' in screen
    assert '/tasks  Esc close - ↑↓ tasks' in screen, 'a one-shot task that finished answers to no control key'
    assert '❯ ⠋ Explore aaaaaaaa' in driver.press('up', 'up', 'up')


def test_selection_stays_on_its_task_as_the_tasks_change() -> None:
    first, second = task('a'), task('b')
    driver = Driver(first, second)
    driver.ui.owner.records = {record.id: record for record in (task('0'), first, second)}
    second.status, second.outcome, second.finished_at = 'finished', 'ok', time.time()
    screen = driver.screen(refresh=True)
    assert '✓ worker bbbbbbbb' in marked(screen)
    assert screen.count('bbbbbbbb is now ok.') == 2, 'over the input and in the activity log'

    driver.ui.owner.records = {first.id: first}
    assert 'worker aaaaaaaa' in marked(driver.screen(refresh=True)), 'a task that left gives its selection away'
    driver.ui.owner.records = {}
    screen = driver.screen(refresh=True)
    assert 'No tasks yet: ask the agent to delegate work.' in screen and '/tasks  Esc close - ↑↓ tasks' in screen
    assert driver.press('down', 'enter', 'ctrl-x') and driver.acts == []


def test_transcript_streams_the_selected_task() -> None:
    other, record = task('b'), task('a')
    record.messages = [
        ModelRequest(parts=[UserPromptPart('inspect a')]),
        ModelResponse(
            parts=[TextPart('Reading the **registry**.'), ToolCallPart('grep', {'pattern': '**/*.py'}, 'call')]
        ),
        ModelRequest(
            parts=[ToolReturnPart('grep', 'tasks.py: def steer', 'call'), UserPromptPart('focus on the tests')]
        ),
    ]
    driver = Driver(record, other)
    screen = driver.screen()
    assert 'Reading the registry.' in screen and 'grep {"pattern":"**/*.py"}' in screen, (
        'a tool call is code, not Markdown'
    )
    assert screen.index('inspect a') < screen.index('Reading') < screen.index('focus on the tests')
    assert 'def steer' not in screen, 'a tool result stays out of the transcript'

    streaming = driver.view.transcript.widget
    driver.ui.partial[record.id] = 'The tests cover'
    assert 'The tests cover' in driver.screen(refresh=True)
    driver.ui.partial[record.id] = 'The tests cover steering.'
    assert 'The tests cover steering.' in driver.screen(refresh=True)
    del driver.ui.partial[record.id]
    assert 'The tests cover steering.' in driver.screen(refresh=True), (
        'a part that ended stays until its response lands'
    )
    record.messages.append(
        ModelResponse(parts=[TextPart('The tests cover steering.'), ToolCallPart('pytest', {}, 'run')])
    )
    screen = driver.screen(refresh=True)
    assert screen.count('The tests cover steering.') == 1 and 'pytest {}' in screen
    assert driver.view.transcript.widget is streaming, 'text that only grew is appended, keeping the scroll position'

    assert 'inspect b' in driver.press('up')
    assert driver.view.transcript.widget is not streaming


def test_transcript_keeps_its_newest_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.task_view._TAIL', 40)
    record = task()
    record.messages = [ModelResponse(parts=[TextPart(f'answer {number} ' + 'x' * 20)]) for number in range(6)]
    driver = Driver(record)
    screen = driver.screen()
    assert 'earlier messages are hidden' in screen and 'answer 5' in screen
    assert 'answer 0' not in screen and 'inspect a' not in screen

    record.messages[:] = [ModelResponse(parts=[TextPart('compacted')])]
    screen = driver.screen(refresh=True)
    assert 'compacted' in screen and 'answer 5' not in screen, 'a history rewritten shorter is shown from its start'


async def test_a_settled_task_shows_the_history_and_usage_its_owner_saved(tmp_path: Path) -> None:
    """A settled task's history is in its owner's saved file only: the view and its usage read it from there once."""
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=tmp_path)
    record = task(outcome='ok')
    record.messages = [
        ModelRequest(parts=[UserPromptPart('inspect a')]),
        ModelResponse(parts=[TextPart('Found the **registry**.')], usage=RequestUsage(input_tokens=7)),
    ]
    reads: list[str] = []

    def history(task_id: str) -> list[ModelMessage]:
        reads.append(task_id)
        return ui.history(task_id)

    def act(action: Action, task_id: str, text: str) -> str:
        raise AssertionError('no action is taken')  # pragma: no cover

    async with ui.router.opened(view=ui):
        assert await ui.owner.restore(record)
        assert record.messages == []
        # Saved by another owner, so its usage is read from the file, in a worker thread as async code does.
        (info,) = await anyio.to_thread.run_sync(ui.listing)
        assert (info.usage.requests, info.usage.input_tokens) == (1, 7)

        def show() -> None:
            view = TaskView(snapshot=lambda: task_rows(ui), act=act, history=history, size=lambda: SIZE)
            view.app.running = True
            assert 'Found the registry.' in frame(view.app)
            for _ in range(3):
                frame(view.app, 0.1)
            assert 'Found the registry.' in frame(view.app)

        # The view runs on its own thread, as `open_tasks` runs it.
        await anyio.to_thread.run_sync(show)
        assert reads == [record.id], 'read once while it stays selected'


def test_a_settled_task_s_history_is_read_again_once_it_settles_again() -> None:
    """A task resumed and settled again has its new history read, not the one it saved before shown again."""
    record = task(outcome='ok')
    reads: list[int] = []

    def history(task_id: str) -> list[ModelMessage]:
        reads.append(record.generation)
        return [ModelResponse(parts=[TextPart(f'answer {record.generation}')])]

    driver = Driver(record, history=history)
    assert 'answer 1' in driver.screen()
    assert 'answer 1' in driver.screen(refresh=True)
    assert reads == [1], 'read once while its generation stays'

    record.generation += 1
    screen = driver.screen(refresh=True)
    assert 'answer 2' in screen and 'answer 1' not in screen
    assert reads == [1, 2]


async def test_the_view_lists_the_saved_tasks_its_owner_skipped_as_damaged(tmp_path: Path) -> None:
    """A saved task file the owner couldn't read is listed in the activity log, so it isn't skipped silently.

    Not a VCR test: the owner reads local files and the view renders them; no model request is made.
    """
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=tmp_path)
    (tmp_path / 'broken.json').write_text('{')
    seen: list[str] = []

    def render(app: LiveApp) -> None:
        app.running = True
        seen.append(frame(app))

    async with ui.router.opened(view=ui):
        assert [problem.path.name for problem in ui.owner.problems] == ['broken.json']
        await open_tasks(ui, run=render)
    [screen] = seen
    # The activity log wraps it to the sidebar's width.
    assert 'Skipped damaged' in screen and 'broken.json' in screen
    assert (tmp_path / 'broken.json').read_text() == '{', 'the file is left for inspection'


def test_each_skipped_task_is_said_with_its_reason() -> None:
    """Not a VCR test: builds the view over no tasks; no model request is made."""
    problems = [
        SavedTaskProblem(path=Path('/tasks') / f'{letter * 32}.json', reason='Cyclic saved task ancestry')
        for letter in 'ab'
    ]
    view = TaskView(snapshot=lambda: [], act=lambda action, task_id, text: '', size=lambda: SIZE, problems=problems)
    assert view.notice == f'Skipped damaged saved task {"b" * 32}.json (Cyclic saved task ancestry); its file is kept.'
    assert view.input.title == f'Steer · {view.notice}', 'the first frame shows the last one over the input'
    # The activity log keeps each, wrapped to the sidebar's width.
    logged = ''.join(''.join(view.log.lines()).split())
    for letter in 'ab':
        assert f'{letter * 32}.json(Cyclicsavedtaskancestry);itsfileiskept.' in logged
    assert 'Skipped damaged' not in Driver(task()).screen(), 'a view with none says nothing about them'


def test_transcript_blocks_escape_terminal_control_and_show_the_directory() -> None:
    record = task()
    record.working_directory = '/policy'
    record.messages = [ModelResponse(parts=[TextPart('safe\x1b[2Jtext')])]
    assert transcript_blocks(record) == ['*Directory: /policy*', '> inspect a', 'safe\\x1b[2Jtext']


def test_transcript_blocks_quote_what_the_delegating_agent_and_the_user_sent() -> None:
    record = task()
    record.messages = [
        ModelRequest(parts=[ParentMessagePart(content='inspect the registry', source=ModelSource('delegating agent'))]),
        ModelResponse(parts=[TextPart('done')]),
        ModelRequest(parts=[UserPromptPart('and the docs?')]),
    ]
    assert transcript_blocks(record) == ['> inspect the registry', 'done', '> and the docs?']


def test_tool_call_arguments_stay_literal_in_the_transcript() -> None:
    record = task()
    record.messages = [
        ModelResponse(parts=[ToolCallPart('shell', {'command': 'a && b`\n&grave;&NewLine;- forged'}, 'c')])
    ]
    assert transcript_blocks(record)[-1] == snapshot(
        '- `shell {"command":"a &amp;&amp; b\'\\n&amp;grave;&amp;NewLine;- forged"}`'
    )
    screen = Driver(record).screen()
    assert 'shell {"command":"a && b\'\\n&grave;&NewLine;- forged"}' in screen, 'one literal row, no forged one'


def test_enter_steers_a_running_task_and_prompts_a_finished_one() -> None:
    running, finished = task('a'), task('b', outcome='ok')
    driver = Driver(running, finished)
    assert 'worker aaaaaaaa' in marked(driver.screen()), 'opens on a running task, not a newer finished one'
    assert '› focus on tx▌' in driver.type('focus on tx')
    assert '› focus on the tests▌' in driver.press('backspace', '\t', *'he tests'), 'a tab is not text'
    pasted = driver.press(*' first', 'enter', 'enter', *'then')
    assert '› focus on the tests first then▌' in pasted and driver.acts == [], 'a pasted line break is a space'
    driver.press(*['backspace'] * len(' first then'))
    screen = driver.press('enter')
    assert driver.acts == [('steer', 'a', 'focus on the tests')]
    assert 'Steer · steer done' in screen and '› Type to steer worker, then Enter.' in screen

    screen = driver.press('down')
    assert 'Prompt ━' in screen and '› Type to prompt worker again, then Enter.' in screen
    assert '/tasks  Ctrl+R resume - Esc close' in screen
    driver.type('and the docs?')
    driver.press('enter')
    assert driver.acts[-1] == ('prompt', 'b', 'and the docs?')
    assert driver.press('enter') and len(driver.acts) == 2, 'an empty message is not sent'


def test_an_unhandled_key_does_not_turn_enter_into_a_pasted_line_break() -> None:
    driver = Driver(task())
    driver.type('focus')
    driver.press('left', 'enter')
    assert driver.acts == [('steer', 'a', 'focus')]


def test_wide_text_keeps_its_tail_and_the_cursor_in_view() -> None:
    driver = Driver(task())
    line = next(line for line in driver.type('漢字' * 60 + 'end').splitlines() if '›' in line)
    assert 'end▌' in line


def test_an_unreadable_history_is_reported_and_read_once() -> None:
    reads: list[str] = []

    def history(task_id: str) -> list[ModelMessage]:
        reads.append(task_id)
        raise FileNotFoundError(2, 'No such file or directory')

    driver = Driver(task(outcome='ok'), history=history)
    screen = driver.screen(refresh=True)
    assert "Prompt · Could not read aaaaaaaa's history: [Errno 2] No such file" in screen
    assert '│ inspect a' in screen
    assert len(reads) == 1


def test_a_message_that_could_not_be_sent_stays_in_the_input() -> None:
    driver = Driver(task(), error='aaaaaaaa finished before it could read that.')
    driver.type('focus')
    screen = driver.press('enter')
    assert '› focus▌' in screen
    assert 'Steer · aaaaaaaa finished before it could read that.' in screen

    one_shot = task(outcome='failed')
    one_shot.resumable = False
    finished = Driver(one_shot)
    finished.type('again')
    screen = finished.press('enter')
    assert '› again▌' in screen and finished.acts == []
    assert 'Finished · worker cannot be resumed, so it takes no messages.' in screen


def test_control_keys_act_on_the_selected_task() -> None:
    running, finished = task('a'), task('b', outcome='ok')
    driver = Driver(running, finished)
    driver.press('ctrl-b', 'ctrl-x')
    assert driver.acts == [('background', 'a', ''), ('stop', 'a', '')]
    assert 'Resume needs a finished task.' in driver.press('ctrl-r')
    assert driver.view.app.running

    assert 'Stop needs a running task.' in driver.press('down', 'ctrl-x')
    assert 'Background needs a running task.' in driver.press('ctrl-b')
    driver.press('ctrl-r')
    assert driver.acts[2:] == [('resume', 'b', '')]
    assert not driver.view.app.running, 'resuming hands the terminal back to the agent'


def test_a_failed_resume_keeps_the_view_open() -> None:
    driver = Driver(task(outcome='ok'), error='This Pax has no prompt to ask the agent to resume a task at.')
    assert 'This Pax has no prompt' in driver.press('ctrl-r')
    assert driver.view.app.running


def test_escape_clears_the_message_then_closes() -> None:
    driver = Driver(task())
    driver.type('never mind')
    assert 'Type to steer worker, then Enter.' in driver.press('escape')
    assert driver.view.app.running
    driver.press('escape')
    assert not driver.view.app.running


def test_page_keys_scroll_the_transcript() -> None:
    record = task()
    record.messages = [ModelResponse(parts=[TextPart(f'line {number}')]) for number in range(60)]
    driver = Driver(record)
    assert 'line 59' in driver.screen()
    screen = driver.press('page-up')
    assert 'line 59' not in screen
    assert 'line 59' in driver.press('page-down', 'page-down')


def test_the_view_closes_when_its_owner_stops_it(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = Driver(task())
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.task_view.worker_stopping', lambda: True)
    driver.screen()
    assert not driver.view.app.running


@pytest.mark.parametrize(
    ('size', 'shown', 'hidden'),
    [
        ((110, 26), ['Tasks', 'Activity', 'Steer'], []),
        ((110, 16), ['Tasks', 'Steer'], ['Activity']),
        ((60, 26), ['Steer', 'worker · aaaaaaaa'], ['Tasks', 'Activity']),
    ],
)
def test_a_small_terminal_gives_its_space_to_the_transcript(
    size: tuple[int, int], shown: list[str], hidden: list[str]
) -> None:
    record = task()
    record.finished_at = None
    record.started_at = time.time() - 3725
    screen = Driver(record, size=size).screen()
    assert all(title in screen for title in shown) and not any(title in screen for title in hidden)
    assert ('1h 2m' in screen) == ('Tasks' in shown), 'a running task shows how long it has run'
    assert ('PgUp/PgDn (Fn+↑/↓) scroll' in screen) == (size[0] == 110), 'the footer keeps the hints that fit'


async def test_perform_steers_while_running_then_offers_a_prompt() -> None:
    gate = asyncio.Event()
    prompted: list[str] = []
    runs: list[asyncio.Task[object] | None] = []

    async def child(record: DelegationTask) -> str:
        await gate.wait()
        return 'done'

    async def prompt_task(record: DelegationTask, text: str) -> None:
        prompted.append(text)
        runs.append(asyncio.current_task())

    ui = Tasks(
        console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None, prompt_task=prompt_task
    )
    async with ui.router.opened(view=ui):
        await ui.owner.delegate(
            agent_name='worker',
            prompt='go',
            conversation_id='root',
            model=None,
            background=True,
            resume=None,
            run=child,
        )
        (record,) = ui.owner.records.values()
        assert await perform(ui, 'steer', record.id, 'focus on the tests') == f'Steered {record.id[:8]}.'
        assert await perform(ui, 'background', record.id) == f'Backgrounded {record.id[:8]}.'
        gate.set()
        await ui.owner.wait_children(None)
        with pytest.raises(ValueError, match='finished before it could read that'):
            await perform(ui, 'steer', record.id, 'too late')
        assert await perform(ui, 'prompt', record.id, 'and the docs?') == f'Prompted {record.id[:8]}.'
        await asyncio.gather(*filter(None, runs))
        assert prompted == ['and the docs?']
        with pytest.raises(LookupError):
            await perform(ui, 'stop', 'unknown')


async def test_perform_stops_and_resumes() -> None:
    sent: list[str] = []
    started = asyncio.Event()

    async def child(record: DelegationTask) -> str:
        started.set()
        await asyncio.Event().wait()
        return 'unreachable'  # pragma: no cover

    ui = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: 'root',
        directory=None,
        send_input=sent.append,
    )
    async with ui.router.opened(view=ui):
        await ui.owner.delegate(
            agent_name='worker',
            prompt='go',
            conversation_id='root',
            model=None,
            background=True,
            resume=None,
            run=child,
        )
        (record,) = ui.owner.records.values()
        await started.wait()
        assert await perform(ui, 'stop', record.id) == f'Stopped {record.id[:8]}.'
        assert record.user_stopped and record.status == 'finished'
        assert await perform(ui, 'resume', record.id) == f'Resuming {record.id[:8]}.'
        assert len(sent) == 1 and record.id in sent[0] and not record.user_stopped


async def test_task_view_displays_backgrounded_tools_and_supports_ctrl_x_cancel() -> None:
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', directory=None, detach_tools=True)
    assert ui.calls is not None
    delegated = task('a', outcome='ok')
    ui.owner.records[delegated.id] = delegated

    # Populate settled ok and failed tool records through real `RunningCalls` completions.
    async with live_tools(('toolok1111', 'fetch_logs'), calls=ui.calls, background=True) as (_, rel_ok):
        inspector_rows(ui)
        rel_ok.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while ui.tool_records()[0].status == 'running':
                await anyio.lowlevel.checkpoint()

    async with live_tools(('toolfail22', 'deploy'), calls=ui.calls, background=True, fail='deploy failed') as (
        _,
        rel_fail,
    ):
        inspector_rows(ui)
        rel_fail.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while ui.tool_records()[1].status == 'running':
                await anyio.lowlevel.checkpoint()

    ok_tool, failed_tool = ui.tool_records()
    assert ok_tool.outcome == 'ok' and failed_tool.outcome == 'failed'

    async with live_tools(('toolrun1234', 'run_command'), calls=ui.calls, background=True):
        rows = inspector_rows(ui)
        assert len(rows) == 4
        assert isinstance(rows[1], ToolRow) and rows[1].tool.id == 'toolok1111'
        assert isinstance(rows[3], ToolRow) and rows[3].tool.id == 'toolrun1234'

        actions: list[tuple[Action, str, str]] = []

        def act(action: Action, target_id: str, text: str) -> str:
            actions.append((action, target_id, text))
            if action == 'stop':
                ui.stop_tool(target_id)
                return f'Stopped {target_id[:8]}.'
            return 'unexpected'  # pragma: no cover

        view = TaskView(snapshot=lambda: inspector_rows(ui), act=act, size=lambda: SIZE)
        view.app.running = True
        screen = frame(view.app)
        assert 'run_command toolrun1' in screen
        assert 'tool · bg' in screen
        assert 'Tool `run_command` takes no messages.' in screen
        assert 'stop' in screen and 'background' not in screen.splitlines()[-1]

        # Unsupported actions on a tool row refuse cleanly with a clear message.
        assert 'does not support background' in press(view.app, 'ctrl-b')
        assert 'does not support resume' in press(view.app, 'ctrl-r')
        press(view.app, *'hello')
        typed = press(view.app, 'enter')
        assert 'Tool `run_command` takes no messages.' in typed
        assert view.draft == 'hello'
        press(view.app, 'escape')

        # Ctrl+X cancels the running tool row and updates its status to cancelled.
        after_stop = press(view.app, 'ctrl-x')
        assert actions == [('stop', 'toolrun1234', '')]
        assert ui.calls.live() == ()
        assert 'Stopped toolrun1.' in after_stop
        assert 'tool · cancelled' in after_stop

        # Pressing Ctrl+X again on the now-finished tool row refuses cleanly.
        assert 'Stop needs a running tool call.' in press(view.app, 'ctrl-x')

        # Inspecting settled ok and failed tool rows shows their status and summary blocks.
        assert 'fetch_logs' in '\n'.join(tool_blocks(ok_tool))
        assert 'failed' in '\n'.join(tool_blocks(failed_tool))
        screen_after_move = press(view.app, 'up')
        assert 'deploy' in screen_after_move and 'tool · failed' in screen_after_move

    # `perform` supports `'stop'` on a running tool call and rejects steer/prompt/background/resume.
    async with live_tools(('toolrun2', 'slow_cmd'), calls=ui.calls, background=True):
        inspector_rows(ui)
        for unsupported in ('steer', 'prompt', 'background', 'resume'):
            with pytest.raises(ValueError, match=f'does not support {unsupported}'):
                await perform(ui, unsupported, 'toolrun2', 'hi')
        assert await perform(ui, 'stop', 'toolrun2') == 'Stopped toolrun2.'
        assert ui.calls.live() == ()
    await ui.aclose_tools()


async def test_tasks_command_stop_and_open_tasks_for_backgrounded_tool(tmp_path: Path) -> None:
    """`/tasks` and `/tasks stop ID` inspect and cancel live Ctrl+B backgrounded tool calls."""
    started = asyncio.Event()
    cleaned_up = asyncio.Event()
    call_counter = 0
    seen_requests: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen_requests.append(list(messages))
        user_texts = [
            str(part.content)
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart)
        ]
        if 'after stop' in user_texts and call_counter == 1:
            yield 'saw-cancelled'
            return
        call_id = f'toolcall_{call_counter}'
        if any(
            isinstance(part, ToolReturnPart) and part.tool_call_id == call_id
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        ):
            yield 'running-in-bg'
            return
        yield {0: DeltaToolCall(name='slow_tool', json_args='{}', tool_call_id=call_id)}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def slow_tool() -> str:
        started.set()
        try:
            await asyncio.Event().wait()
            return 'unreachable'  # pragma: no cover
        finally:
            cleaned_up.set()

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    shell.shown_in(None)

    async def start_and_background() -> BackgroundToolRecord:
        nonlocal call_counter
        call_counter += 1
        started.clear()
        cleaned_up.clear()

        async def promote() -> str:
            await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)
            return shell.tasks.promote()

        promote_task = asyncio.create_task(promote())
        outcome = await shell.run_turn(TurnStart(text=f'run {call_counter}'))
        assert outcome.outcome == 'completed', outcome.error
        assert await asyncio.wait_for(promote_task, timeout=READINESS_WAIT_TIMEOUT) == (
            'Moved `slow_tool` to background.'
        )
        return shell.tasks.tool_records()[-1]

    async with shell.process, agent:
        # 1. `/tasks stop ID` cancels the live detached tool; background/resume refuse clearly.
        rec1 = await start_and_background()
        assert rec1.status == 'running' and rec1.tool_name == 'slow_tool'
        with pytest.raises(ValueError, match='already running in the background'):
            await shell.tasks_command(['background', rec1.id[:8]])
        with pytest.raises(ValueError, match='cannot be resumed'):
            await shell.tasks_command(['resume', rec1.id[:8]])

        stopped_msg = await shell.tasks_command(['stop', rec1.id[:8]])
        assert stopped_msg == f'Stopped tool `slow_tool` [{rec1.id[:8]}].'
        await asyncio.wait_for(cleaned_up.wait(), timeout=READINESS_WAIT_TIMEOUT)
        cid = shell.session.summary.id
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while not shell.tasks.waiting(cid):
                await anyio.lowlevel.checkpoint()
        assert rec1.status == 'finished' and rec1.outcome == 'cancelled'
        assert shell.tasks.waiting(cid) is True
        with pytest.raises(ValueError, match='already finished'):
            await shell.tasks_command(['stop', rec1.id[:8]])

        # The cancelled call delivers a failed `BackgroundToolResultPart` on the model's next request.
        after_stop = await shell.run_turn(TurnStart(text='after stop'))
        assert after_stop.outcome == 'completed', after_stop.error
        assert shell.tasks.waiting(cid) is False
        last_req_str = str(seen_requests[-1])
        assert '<pyai:data kind="background_tools.tool_result" tool_name="slow_tool"' in last_req_str
        assert 'outcome="failed"' in last_req_str
        assert 'cancelled' in last_req_str
        cancelled_parts = [p for p in bg_result_parts(shell.session.messages) if p.tool_call_id == rec1.call_id]
        assert len(cancelled_parts) == 1
        assert cancelled_parts[0].outcome == 'failed'
        assert 'cancelled' in str(cancelled_parts[0].content)

        # 2. `/tasks` live inspector (`open_tasks`) displays the backgrounded tool and cancels it on Ctrl+X.
        rec2 = await start_and_background()
        screens: list[str] = []

        def run_view(app: LiveApp) -> None:
            app.running = True
            screens.append(press(app, 'ctrl-x', 'escape'))

        assert await open_tasks(shell.tasks, run=run_view) == ''
        await asyncio.wait_for(cleaned_up.wait(), timeout=READINESS_WAIT_TIMEOUT)
        assert rec2.status == 'finished' and rec2.outcome == 'cancelled'
        assert 'slow_tool' in screens[0] and 'Stopped' in screens[0]

    await shell.close('exit')

    # 3. Direct checks for `Tasks` tool-record edge branches using real `RunningCalls` snapshots.
    conv = ['c1']
    real_calls = RunningCalls()
    ui = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: conv[0], directory=None, calls=real_calls)
    async with live_tools(('same_id', 'cmd_a'), ('fg_only', 'fg_cmd'), calls=real_calls, conversation_id='c1'):
        [cmd_a_snap] = [c for c in real_calls.live() if c.call_id == 'same_id']
        assert real_calls.background(cmd_a_snap) is True
        [r1] = ui.tool_records()
        assert r1.id == 'same_id' and r1.status == 'running'
        # Conversation isolation: other conversation sees none, and `_tool_record` returns None.
        conv[0] = 'c2'
        assert ui.tool_records() == ()
        assert ui.is_tool('same_id') is False
        with pytest.raises(LookupError):
            ui.stop_tool('same_id')
        conv[0] = 'c1'

    # Leaving `calls.live()` before `_on_tool_complete` fires must NOT fabricate `'ok'`.
    [r1_pending] = ui.tool_records()
    assert r1_pending.status == 'running' and r1_pending.outcome is None

    # Reusing the same `call_id` on a new real invocation allocates a suffixed record id (`same_id#1`).
    async with live_tools(('same_id', 'cmd_b'), calls=real_calls, conversation_id='c1', background=True):
        [_, rec_dup] = ui.tool_records()
        assert rec_dup.id == 'same_id#1'
    # Once finished, `calls.cancel` refuses -> `stop_tool` marks it finished and raises ValueError.
    with pytest.raises(ValueError, match='already finished'):
        ui.stop_tool(rec_dup.id)
    assert rec_dup.status == 'finished'

    # `resolve_target` matches unique prefix, rejects ambiguous/unknown, and resolves delegated tasks too.
    t1 = DelegationTask(
        id='unique_task_1234', agent_name='worker', prompt='inspect', conversation_id='c1', started_at=1.0
    )
    ui.owner.records[t1.id] = t1
    assert ui.resolve_target('unique_task') is t1
    assert ui.resolve_target('same_id#') is rec_dup
    with pytest.raises(ValueError, match='unknown or ambiguous'):
        ui.resolve_target('same_id')
    with pytest.raises(ValueError, match='unknown or ambiguous'):
        ui.resolve_target('missing')
    # A detached tool that completes without a prior `/tasks` record still queues its completion cleanly.
    ui_untracked = Tasks(
        console=Console(file=io.StringIO()),
        conversation_id=lambda: 'c1',
        directory=None,
        detach_tools=True,
    )
    assert ui_untracked.calls is not None
    async with live_tools(('untracked', 'x'), calls=ui_untracked.calls, conversation_id='c1', background=True):
        pass
    assert ui_untracked.waiting('c1') is True
    await ui_untracked.aclose_tools()


async def test_tool_records_preserves_failed_and_error_outcomes_across_inspector_refresh(tmp_path: Path) -> None:
    """Inspector refresh after a tool finishes and before `on_complete` runs must never stamp `'ok'`."""
    retry_started = asyncio.Event()
    boom_started = asyncio.Event()
    release = asyncio.Event()
    mid_refresh: list[list[tuple[str, str, str | None]]] = []

    def _schedule_mid_window_refresh() -> None:
        loop = asyncio.get_running_loop()

        def _refresh() -> None:
            inspector_rows(shell.tasks)
            mid_refresh.append([(r.id, r.status, r.outcome) for r in shell.tasks.tool_records()])

        # Run right after the tool coroutine exits (when `calls.live()` drops it) and before `on_complete` settles.
        loop.call_soon(loop.call_soon, _refresh)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(
            isinstance(part, ToolReturnPart) for msg in messages if isinstance(msg, ModelRequest) for part in msg.parts
        ):
            yield 'bg-started'
            return
        yield {
            0: DeltaToolCall(name='retry_tool', json_args='{}', tool_call_id='call_retry'),
            1: DeltaToolCall(name='boom_tool', json_args='{}', tool_call_id='call_boom'),
        }

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def retry_tool() -> str:
        retry_started.set()
        try:
            await release.wait()
            raise ModelRetry('try again')
        finally:
            _schedule_mid_window_refresh()

    @agent.tool_plain
    async def boom_tool() -> str:
        boom_started.set()
        try:
            await release.wait()
            raise RuntimeError('internal boom')
        finally:
            _schedule_mid_window_refresh()

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=False),
        settings=Settings(model=None, permissions='full', code_mode=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        workspace=tmp_path,
        load_plugins=False,
        signals=False,
    )
    shell.shown_in(None)
    assert shell.tasks.calls is not None

    async with shell.process, agent:

        async def promote_all() -> None:
            await asyncio.wait_for(
                asyncio.gather(retry_started.wait(), boom_started.wait()), timeout=READINESS_WAIT_TIMEOUT
            )
            shell.tasks.background_all(shell.tasks.background_candidates())

        promoter = asyncio.create_task(promote_all())
        outcome = await shell.run_turn(TurnStart(text='run both'))
        assert outcome.outcome == 'completed', outcome.error
        await asyncio.wait_for(promoter, timeout=READINESS_WAIT_TIMEOUT)

        release.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            while any(r.status == 'running' for r in shell.tasks.tool_records()):
                await anyio.lowlevel.checkpoint()

    await shell.close('exit')

    # Mid-window refresh never claimed `'ok'` before `_on_tool_complete` supplied the real outcomes.
    assert mid_refresh
    assert all(outcome != 'ok' for snap in mid_refresh for _, _, outcome in snap)
    by_id = {r.id: (r.status, r.outcome) for r in shell.tasks.tool_records()}
    assert by_id == {'call_retry': ('finished', 'failed'), 'call_boom': ('finished', 'error')}


async def test_failed_task_shows_error_summary_in_sidebar_and_details() -> None:
    """A failed task shows its error summary in the `/tasks` sidebar and full details in the transcript pane."""
    record = task('f', agent='researcher', outcome='failed')
    record.output = (
        'Usage limit reached on openai-codex:gpt-5.4 (resets in 3 days).\n'
        'Action: Delegate on another available model.\n'
        'Details: ModelQuotaExceededError: 429'
    )
    record.error_summary = 'Usage limit reached on openai-codex:gpt-5.4 (resets in 3 days).'
    screen = Driver(record).screen()
    lines = screen.splitlines()
    sidebar_state = lines[lines.index(marked(screen)) + 1].split('│')[1]
    assert 'failed: Usage limit reached' in sidebar_state
    assert 'Action: Delegate on another available model.' in screen
    assert 'Details: ModelQuotaExceededError: 429' in screen

    unclassified = task('u', agent='researcher', outcome='failed')
    unclassified.output = 'RuntimeError: private child text'
    screen = Driver(unclassified).screen()
    lines = screen.splitlines()
    assert 'private child text' not in lines[lines.index(marked(screen)) + 1]


async def test_task_view_highlights_and_selects_undelivered_background_reports() -> None:
    """Opening `/tasks` selects an undelivered background report and marks it, and an orphan's, in the sidebar."""
    older_delivered = DelegationTask(
        id='a' * 32,
        agent_name='worker',
        prompt='old',
        conversation_id='root',
        background=True,
        status='finished',
        outcome='ok',
        output='old output',
        delivered=True,
        started_at=100.0,
        finished_at=105.0,
    )
    undelivered = DelegationTask(
        id='b' * 32,
        agent_name='worker',
        prompt='review',
        conversation_id='root',
        background=True,
        status='finished',
        outcome='ok',
        output='final findings from review',
        delivered=False,
        started_at=90.0,
        finished_at=95.0,
    )
    grandchild = DelegationTask(
        id='c' * 32,
        parent_id=older_delivered.id,
        agent_name='worker',
        prompt='sub-check',
        conversation_id='root',
        background=True,
        status='finished',
        outcome='ok',
        output='orphaned child output',
        delivered=False,
        started_at=80.0,
        finished_at=85.0,
    )
    running_parent = DelegationTask(
        id='d' * 32,
        agent_name='worker',
        prompt='still going',
        conversation_id='root',
        background=True,
        status='running',
        started_at=70.0,
    )
    child_of_running = DelegationTask(
        id='e' * 32,
        parent_id=running_parent.id,
        agent_name='worker',
        prompt='waiting on parent',
        conversation_id='root',
        background=True,
        status='finished',
        outcome='ok',
        output='child output',
        delivered=False,
        started_at=75.0,
        finished_at=76.0,
    )

    # Without a running task, selects the newest undelivered report even when a newer delivered task exists.
    driver = Driver(older_delivered, undelivered, grandchild)
    assert driver.view.selected == undelivered.id
    rendered = driver.screen()
    assert 'undelivered' in rendered
    assert 'not yet delivered' in rendered
    assert 'final findings from review' in rendered

    # A grandchild whose parent is still running is not marked undelivered.
    rows = task_rows(Driver(running_parent, child_of_running).ui)
    child_row = next(row for row in rows if row.task.id == child_of_running.id)
    assert not child_row.undelivered
    assert not any('parent task' in block for block in transcript_blocks(child_of_running, [], undelivered=False))

    # Viewing an orphaned grandchild in `open_tasks` keeps its notice/output visible across refreshes and leaves
    # `delivered=False` so resuming the parent can still receive it; it adds no panel warning while it waits.
    orphan_ui = tasks_ui()
    orphan_ui.owner.records = {older_delivered.id: older_delivered, grandchild.id: grandchild}
    assert not any('undelivered' in row for row in orphan_ui.rows('*'))
    seen_frames: list[str] = []

    def render_twice(app: LiveApp) -> None:
        app.running = True
        seen_frames.append(frame(app))
        seen_frames.append(frame(app, 0.3))

    assert '*Report not yet delivered: resume its parent task to deliver it.*' in transcript_blocks(
        grandchild, [], undelivered=True
    )
    await open_tasks(orphan_ui, run=render_twice)
    assert all('not yet delivered' in screen and 'orphaned child output' in screen for screen in seen_frames)
    assert not grandchild.delivered

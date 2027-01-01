"""Identical sub-agent failures of one fan-out share a transcript row.

Not VCR tests: a live shell drives scripted `FunctionModel` failures and makes no provider request.
"""

import asyncio
import io
import re
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Literal

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from pydantic_ai import AgentStreamEvent
from pydantic_ai.exceptions import ModelQuotaExceededError
from pydantic_ai.messages import ModelMessage, ModelRequest
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.sub_agents import (
    DelegationFinishedEvent,
    DelegationOutcome,
    DelegationStartedEvent,
    DelegationTask,
    DelegationTaskEvent,
)
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import TaskRenderer
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.tasks import Tasks
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering.task_failures import print_row
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.sub_agents._sent import sent_texts
from tests.pax.test_tasks import task_texts

REASON = 'Usage limit reached on function:function::stream (resets in 3 days).'


def transcript_rows(surface: PromptSurface) -> list[str]:
    rows = [Text.from_ansi(row).plain.rstrip() for row in surface.transcript.frame(width=160, height=200).rows]
    return [row for row in rows if row]


class FanOut:
    """A scripted parent and its six children: three fail at first, three as a turn reads the first reports."""

    def __init__(self, *, during_turn: bool) -> None:
        self.during_turn = during_turn
        self.started = self.failed = 0
        self.all_started, self.first_failures, self.three_failed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        self.turn_failures, self.all_failed, self.replied = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        request = messages[0]
        assert isinstance(request, ModelRequest)
        prompt = sent_texts([request])[0]
        if prompt.startswith('child'):
            await self.wait_to_fail(prompt)
            if prompt == 'child 5':
                yield 'partial'
            raise ModelQuotaExceededError('demo:quota', 'usage limit reached', body={'resets_in_seconds': 259200})
        reports = sum(len(task_texts(message)) for message in messages if isinstance(message, ModelRequest))
        if reports == 6:
            yield 'All six failed.'
            self.replied.set()
        elif reports:
            self.turn_failures.set()
            await self.all_failed.wait()
            yield 'Some failed.'
        elif len(messages) == 1:
            yield {
                i: DeltaToolCall(
                    name='delegate_task',
                    json_args=f'{{"agent_name":"self","task":"child {i}","background":true}}',
                    tool_call_id=f'call-{i}',
                )
                for i in range(6)
            }
        else:
            if self.during_turn:
                await self.all_started.wait()
                self.first_failures.set()
                await self.three_failed.wait()
            yield 'Launched.'

    async def wait_to_fail(self, prompt: str) -> None:
        self.started += 1
        if self.started == 6:
            self.all_started.set()
        await (self.turn_failures if prompt >= 'child 3' else self.first_failures).wait()

    def observe(self, update: DelegationTaskEvent) -> None:
        if update.task.status == 'finished' and update.event is None:
            self.failed += 1
            if self.failed == 3:
                self.three_failed.set()
            elif self.failed == 6:
                self.all_failed.set()


@pytest.mark.parametrize('during_turn', [False, True])
@pytest.mark.parametrize('transcript', ['full', 'compact'])
async def test_a_fan_outs_identical_failures_share_a_row_in_a_live_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transcript: Literal['full', 'compact'], during_turn: bool
) -> None:
    """The first three fail while the session is idle or its turn runs, and child 5 streams before it fails."""
    fan_out = FanOut(during_turn=during_turn)
    shell = create_shell(
        create_stock_agent(FunctionModel(stream_function=fan_out.stream)),
        deps=None,
        plugins=[Coder(repo_context=False)],
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=160, height=50),
        settings=Settings(model=None, transcript=transcript),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    observer = shell.tasks.owner.observer
    assert observer is not None

    async def observe(update: DelegationTaskEvent) -> None:
        await observer(update)
        fan_out.observe(update)

    shell.tasks.owner.observer = observe
    changed = shell.live_session.changed
    idle = asyncio.Event()

    def track() -> None:
        changed()
        if not shell.turning:
            idle.set()

    monkeypatch.setattr(shell.live_session, 'changed', track)

    async def turn_ended() -> None:
        idle.clear()
        track()
        await idle.wait()

    rows: list[str] = []
    expanded: list[str] = []
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
    ):
        async with anyio.create_task_group() as group:
            group.start_soon(shell.run)
            pipe.send_text('launch\r')
            await fan_out.all_started.wait()
            if not during_turn:
                await turn_ended()
                fan_out.first_failures.set()
            await fan_out.replied.wait()
            await turn_ended()
            assert shell.editor is not None
            surface = shell.editor.output
            rows = transcript_rows(surface)
            surface.toggle_details()
            expanded = transcript_rows(surface)
            shell.editor.submit('/exit')
    # The children that never answered are listed in the shared row; only the row's first keeps its start row.
    shown = [re.sub(r'\[\w+\]', '[ID]', row) for row in rows if row.startswith(('●', '  └')) or 'failed.' in row]
    assert re.fullmatch(r'● general-purpose \[ID\] · function::stream child [0-2]', shown[0])
    assert shown[1] == f'● 6 sub-agents failed: {REASON} · /tasks to inspect · ctrl+o to expand'
    # A turn reads the reports queued by then, so how many share a row varies; each reply follows a single row.
    shown.remove('● general-purpose [ID] · function::stream child 5')
    assert shown[3::2] == [*['Some failed.'] * (len(shown[3::2]) - 1), 'All six failed.']
    report = re.compile(rf'● (?:(\d) sub-agents|general-purpose \[ID\]) · failed: {re.escape(REASON)}')
    assert sum(int(match[1] or 1) for row in shown[2::2] if (match := report.match(row))) == 6
    members = [match[1] for row in expanded if (match := re.match(r'  └ general-purpose \[\w+\] (child \d) · ', row))]
    assert sorted(members) == [f'child {i}' for i in range(6)]
    assert sum('Action: Quota is exhausted' in row for row in expanded) == 6


def live_console(output: io.StringIO | None = None) -> tuple[Console, PromptSurface]:
    surface = PromptSurface(output=output or io.StringIO(), size=lambda: (160, 50))
    return Console(file=surface, force_terminal=True, width=160, height=50), surface


class Failures:
    """Fails tasks of one `Tasks` view."""

    def __init__(self, console: Console, *, task_renderers: Sequence[TaskRenderer] = ()) -> None:
        self.conversation = 'root'
        self.tasks = Tasks(
            console=console, conversation_id=lambda: self.conversation, task_renderers=lambda: task_renderers
        )
        self.count = 0

    async def fail(
        self,
        *,
        reason: str | None = 'Out of quota.',
        started_at: float = 0.0,
        parent_id: str | None = None,
        outcome: DelegationOutcome = 'failed',
        started: bool = False,
    ) -> DelegationTask:
        self.count += 1
        record = DelegationTask(
            id=str(self.count) * 32,
            agent_name='worker',
            prompt='inspect',
            conversation_id=self.conversation,
            parent_id=parent_id,
            started_at=started_at,
        )
        self.tasks.owner.records[record.id] = record
        start = DelegationStartedEvent(
            agent_name='worker', task='inspect', truncated=False, model=None, task_id=record.id
        )
        if started:
            await self.tasks.observe(DelegationTaskEvent(task=record, event=start))
        event = DelegationFinishedEvent(
            agent_name='worker',
            outcome=outcome,
            output=reason or 'TypeError: private',
            truncated=False,
            usage=None,
            duration_ms=1000,
            task_id=record.id,
            error_summary=reason,
        )
        await self.tasks.observe(DelegationTaskEvent(task=record, event=event))
        return record


async def test_failures_of_another_parent_outcome_or_conversation_get_their_own_row() -> None:
    console, surface = live_console()
    failures = Failures(console)
    await failures.fail()
    await failures.fail(parent_id='p')
    await failures.fail(outcome='error')
    failures.conversation = 'other'
    await failures.fail()
    row = '  └ failed: Out of quota. · 1s · /tasks to inspect'
    assert transcript_rows(surface) == [row, row, row.replace('failed', 'error'), row]


async def test_only_identical_failures_of_tasks_already_running_share_a_row() -> None:
    console, surface = live_console()
    failures = Failures(console)
    await failures.fail()
    assert transcript_rows(surface) == ['  └ failed: Out of quota. · 1s · /tasks to inspect']
    await failures.fail()
    await failures.fail(reason='Timed out.')
    await failures.fail()
    shared = '● 3 sub-agents failed: Out of quota. · /tasks to inspect · ctrl+o to expand'
    other = '  └ failed: Timed out. · 1s · /tasks to inspect'
    assert transcript_rows(surface) == [shared, other]
    # A retry started once the failure showed gets a row of its own.
    await failures.fail(started_at=time.time() + 60)
    assert transcript_rows(surface) == [shared, other, '  └ failed: Out of quota. · 1s · /tasks to inspect']


async def test_failures_without_a_classified_reason_keep_their_own_rows() -> None:
    console, surface = live_console()
    failures = Failures(console)
    await failures.fail(reason=None)
    await failures.fail(reason=None)
    assert transcript_rows(surface) == ['  └ failed · 1s · /tasks to inspect'] * 2


async def test_a_failure_a_plugin_renders_keeps_its_own_row() -> None:
    console, surface = live_console()
    failures = Failures(console, task_renderers=[lambda progress: Text('plugin row')])
    await failures.fail()
    await failures.fail()
    assert transcript_rows(surface) == ['  └ failed: Out of quota. · 1s · /tasks to inspect', 'plugin row'] * 2


async def test_a_joined_failure_never_shows_its_held_start_row() -> None:
    console, surface = live_console()
    failures = Failures(console)
    await failures.fail(started=True)
    record = await failures.fail(started=True)
    await failures.tasks.observe(DelegationTaskEvent(task=record, model_name='too-late'))
    assert transcript_rows(surface) == [
        '● worker [11111111] inspect',
        '● 2 sub-agents failed: Out of quota. · /tasks to inspect · ctrl+o to expand',
    ]


async def test_a_failure_arriving_while_the_first_one_prints_joins_it() -> None:
    console, surface = live_console()
    failures = Failures(console)
    printing, second_arrived = asyncio.Event(), asyncio.Event()

    async def sink(event: AgentStreamEvent) -> None:
        printing.set()
        await second_arrived.wait()
        row = failures.tasks.row(event)
        assert row is not None
        print_row(console, row)

    failures.tasks.sink = sink
    async with anyio.create_task_group() as group:
        group.start_soon(failures.fail)
        await printing.wait()
        group.start_soon(failures.fail)
        await anyio.wait_all_tasks_blocked()
        second_arrived.set()
    assert transcript_rows(surface) == ['● 2 sub-agents failed: Out of quota. · /tasks to inspect · ctrl+o to expand']


async def test_a_failure_row_that_can_no_longer_change_is_followed_by_a_new_one() -> None:
    row = '  └ failed: Out of quota. · 1s · /tasks to inspect'
    console, surface = live_console()
    failures = Failures(console)
    await failures.fail()
    surface.transcript.mark_printed()
    await failures.fail()
    assert transcript_rows(surface) == [row, row]
    _, other_surface = live_console()
    console.file = other_surface
    await failures.fail()
    assert transcript_rows(other_surface) == [row]

    output = io.StringIO()
    plain = Failures(Console(file=output, width=160))
    await plain.fail()
    await plain.fail()
    assert output.getvalue().splitlines() == [row, row]


async def test_a_row_the_transcript_dropped_is_followed_by_a_new_one() -> None:
    console, surface = live_console()
    surface.transcript.max_chars = 110
    failures = Failures(console)
    await failures.fail()
    console.print('x' * 80)
    await failures.fail()
    assert transcript_rows(surface)[-1] == '  └ failed: Out of quota. · 1s · /tasks to inspect'

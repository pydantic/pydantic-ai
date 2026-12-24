"""Identical sub-agent failures of one fan-out share a transcript row.

Not VCR tests: a live shell drives scripted `FunctionModel` failures and makes no provider request.
"""

import asyncio
import io
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from pydantic_ai.exceptions import ModelQuotaExceededError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.sub_agents import (
    DelegationFinishedEvent,
    DelegationOutcome,
    DelegationTask,
    DelegationTaskEvent,
    TaskOutputPart,
)
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.runtime.tasks import Tasks
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering.history import render_history
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer, render_markdown
from pydantic_ai_pax.ui.rendering.task_reports import TaskReports
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.sub_agents._sent import sent_texts
from tests.pax.test_tasks import task_texts

REASON = 'Usage limit reached on function:function::stream (resets in 3 days).'


def transcript_rows(surface: PromptSurface) -> list[str]:
    rows = [Text.from_ansi(row).plain.rstrip() for row in surface.transcript.frame(width=160, height=200).rows]
    return [row for row in rows if row]


@pytest.mark.parametrize('transcript', ['full', 'compact'])
async def test_a_fan_outs_identical_failures_share_a_row_in_a_live_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transcript: str
) -> None:
    """Three of six children fail while the session is idle, three during the turn that reads the first reports.

    The last one streams first, so its start row lands between the failures.
    """
    idle_failures, turn_failures, all_failed, replied = (asyncio.Event() for _ in range(4))
    started = failed = 0
    all_started = asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal started
        request = messages[0]
        assert isinstance(request, ModelRequest)
        first = sent_texts([request])[0]
        if first.startswith('child'):
            started += 1
            if started == 6:
                all_started.set()
            late = first >= 'child 3'
            await (turn_failures if late else idle_failures).wait()
            if first == 'child 5':
                yield 'partial'
            raise ModelQuotaExceededError('demo:quota', 'usage limit reached', body={'resets_in_seconds': 259200})
        reports = sum(len(task_texts(message)) for message in messages if isinstance(message, ModelRequest))
        if reports == 6:
            yield 'All six failed.'
            replied.set()
        elif reports:
            turn_failures.set()
            await all_failed.wait()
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
            yield 'Launched.'

    store = SettingsStore(tmp_path / 'config.db')
    store.set('display.transcript', transcript)
    shell = create_shell(
        create_stock_agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=[Coder(repo_context=False)],
        usage_limits=None,
        console=Console(file=io.StringIO(), force_terminal=True, width=160, height=50),
        settings=None,
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    observer = shell.tasks.owner.observer
    assert observer is not None

    async def observe(update: DelegationTaskEvent) -> None:
        nonlocal failed
        await observer(update)
        if update.task.status == 'finished' and update.event is None:
            failed += 1
            if failed == 6:
                all_failed.set()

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
            await all_started.wait()
            await turn_ended()
            idle_failures.set()
            await replied.wait()
            await turn_ended()
            assert shell.editor is not None
            surface = shell.editor.output
            rows = transcript_rows(surface)
            surface.toggle_details()
            expanded = transcript_rows(surface)
            shell.editor.submit('/exit')
    # The children that never answered are listed in the shared row; only the row's first keeps its start row.
    shown = [row for row in rows if row.startswith(('●', '  └')) or 'failed.' in row]
    assert [re.sub(r'\[\w+\]', '[ID]', re.sub(r'child [0-2]', 'child N', row)) for row in shown] == [
        '● general-purpose [ID] · function::stream child N',
        f'● 6 sub-agents failed: {REASON} · /tasks to inspect · ctrl+o to expand',
        '● general-purpose [ID] · function::stream child 5',
        f'● 3 sub-agents · failed: {REASON} · ctrl+o to expand',
        'Some failed.',
        f'● 3 sub-agents · failed: {REASON} · ctrl+o to expand',
        'All six failed.',
    ]
    members = [match[1] for row in expanded if (match := re.match(r'  └ general-purpose \[\w+\] (child \d) · ', row))]
    assert sorted(members) == [f'child {i}' for i in range(6)]
    assert sum('Action: Quota is exhausted' in row for row in expanded) == 6


def live_console(output: io.StringIO | None = None) -> tuple[Console, PromptSurface]:
    surface = PromptSurface(output=output or io.StringIO(), size=lambda: (160, 50))
    return Console(file=surface, force_terminal=True, width=160, height=50), surface


class Failures:
    """Fails tasks of one `Tasks` view."""

    def __init__(self, console: Console) -> None:
        self.conversation = 'root'
        self.tasks = Tasks(console=console, conversation_id=lambda: self.conversation)
        self.count = 0

    async def fail(
        self,
        *,
        reason: str = 'Out of quota.',
        started_at: float = 0.0,
        parent_id: str | None = None,
        outcome: DelegationOutcome = 'failed',
    ) -> None:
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
        event = DelegationFinishedEvent(
            agent_name='worker',
            outcome=outcome,
            output=reason,
            truncated=False,
            usage=None,
            duration_ms=1000,
            task_id=record.id,
            error_summary=reason,
        )
        await self.tasks.observe(DelegationTaskEvent(task=record, event=event))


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


def report(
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
    console, surface = live_console()
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[report('1'), report('4', output='Timed out.')]),
        ModelRequest(parts=[report('2', output='Out of quota.\nDetails: other'), report('3')]),
        ModelRequest(parts=[report('a', output='Invalid:\nname'), report('b', output='Invalid:\nage')]),
        ModelResponse(parts=[ToolCallPart('look', {})]),
        ModelRequest(parts=[report('5', output='Timed out.')]),
        ModelRequest(parts=[UserPromptPart('again'), report('6', output='Timed out.')]),
        ModelResponse(parts=[TextPart('noted')]),
        ModelRequest(parts=[report('7', outcome='ok', output='Same'), report('8', outcome='ok', output='Same')]),
    ]
    await render_history(messages, console=console, renderer=renderer)
    assert [row for row in transcript_rows(surface) if '·' in row] == [
        '● 3 sub-agents · failed: Out of quota. · ctrl+o to expand',
        '● worker [44444444] · failed: Timed out.',
        '● worker [aaaaaaaa] · failed: Invalid: name · ctrl+o to expand',
        '● worker [bbbbbbbb] · failed: Invalid: age · ctrl+o to expand',
        '● worker [55555555] · failed: Timed out.',
        '● worker [66666666] · failed: Timed out.',
        '● worker [77777777] · done: Same',
        '● worker [88888888] · done: Same',
    ]


async def test_a_row_the_transcript_dropped_or_printed_is_followed_by_a_new_one() -> None:
    console, surface = live_console()
    surface.transcript.max_chars = 110
    failures = Failures(console)
    await failures.fail()
    console.print('x' * 80)
    await failures.fail()
    assert transcript_rows(surface)[-1] == '  └ failed: Out of quota. · 1s · /tasks to inspect'

    console, surface = live_console()
    surface.transcript.max_chars = 110
    reports = TaskReports()
    reports.print(console, report('1'), render_markdown=render_markdown)
    console.print('x' * 80)
    reports.print(console, report('2'), render_markdown=render_markdown)
    assert transcript_rows(surface)[-1].startswith('● worker [22222222] · failed: Out of quota.')
    surface.transcript.mark_printed()
    reports.print(console, report('3'), render_markdown=render_markdown)
    assert transcript_rows(surface)[-1].startswith('● worker [33333333] · failed: Out of quota.')

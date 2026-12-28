"""`/fork` and `/forks`: parsing, history snapshots, cancellation, and status."""

import asyncio
import gc
import io
import json
import logging
import signal
import sqlite3
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import ClassVar, Generic, TypeVar

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.utils import Event
from rich.console import Console
from rich.text import Text
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    AgentStreamEvent,
    CompactionPart,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.step_persistence import conversations as conversations_store
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary
from pydantic_ai_pax import chat
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import ForkEnd, ForkInfo, ForkStatus, HostEvent, Plugin, TurnEnd, TurnStart
from pydantic_ai_pax.runtime import forks as forks_module
from pydantic_ai_pax.runtime.forks import USAGE, ForkRecord, Forks, parse_fork_args
from pydantic_ai_pax.runtime.rewind import ForkPoint, fork_points
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus.fork import fork_conversation
from pydantic_ai_pax.ui.menus.menu_worker import without_terminal
from pydantic_ai_pax.ui.prompt.image_input import ImageInput
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from pydantic_ai_pax.ui.rendering.spinners import BUILTIN_SPINNERS, DEFAULT_SPINNER
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.menu_script import Script as MenuScript, pick
from tests.pax.test_sessions import saved_session

PromptT = TypeVar('PromptT')


def last_prompt(messages: list[ModelMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, ModelRequest):  # pragma: no branch
            for part in message.parts:  # pragma: no branch
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):  # pragma: no branch
                    return part.content
    raise AssertionError('no prompt')  # pragma: no cover


class Model:
    """Answers each prompt, records what the model saw, and can block or fail on request."""

    def __init__(self) -> None:
        self.seen: dict[str, int] = {}
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def respond(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        prompt = last_prompt(messages)
        self.seen[prompt] = len(messages)
        if prompt == 'block':
            self.started.set()
            await self.release.wait()
        if prompt == 'stubborn':
            self.started.set()
            try:
                await anyio.sleep_forever()
            except asyncio.CancelledError:
                await anyio.sleep_forever()
        if prompt == 'explode':
            raise RuntimeError('provider down\nsecond line')
        if prompt == 'cancel me':
            signal.raise_signal(signal.SIGINT)
            await asyncio.Event().wait()
        yield f'**answer** to {prompt}'


def shell_for(tmp_path: Path, model: Model, output: io.StringIO):
    return create_shell(
        Agent(FunctionModel(stream_function=model.respond)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=200),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('fix the bug', (None, 'fix the bug')),
        ('$openai:gpt-5  fix it ', ('openai:gpt-5', 'fix it')),
        ('$test', ('test', '')),
        ('@test', ('test', '')),
        ('@ fix it', (None, 'fix it')),
        ('@test\tfix it', ('test', 'fix it')),
        ('@test\nfix it\nand this', ('test', 'fix it\nand this')),
    ],
)
def test_parse_fork_args(text: str, expected: tuple[str | None, str]) -> None:
    assert parse_fork_args(text) == expected


def test_raw_commands_keep_quotes() -> None:
    commands = Commands()
    commands.register(Command(name='echo', description='echo', handler=lambda args: repr(args), raw=True))
    commands.register(Command(name='words', description='words', handler=lambda args: repr(args)))
    assert commands.execute('/echo  don\'t "split" me ') == repr(['don\'t "split" me '])
    assert commands.execute('/echo') == '[]'
    assert commands.execute('/words "a b" c') == repr(['a b', 'c'])
    assert commands.execute('/') == '/echo: echo\n/words: words'


async def test_fork_copies_history_and_reports(tmp_path: Path) -> None:
    model, output = Model(), io.StringIO()
    shell = shell_for(tmp_path, model, output)
    await shell.session.prompt('first')
    before = shell.session.messages

    started = await shell.commands.execute_async("/fork what's next")
    assert started.startswith('fork #1 (agent default) started in the background.')
    (record,) = shell.forks.records
    await record.task

    assert model.seen["what's next"] == len(before) + 1
    assert shell.session.messages == before
    assert record.status == 'done'
    assert record.session_id is not None
    assert record.session_id != shell.session.summary.id
    text = output.getvalue()
    assert 'FORK #1 RESPONSE' in text
    assert "\x1b[1manswer\x1b[22m to what's next" in text  # Rendered as Markdown, not raw asterisks.
    assert 'FORK #1 RESPONSE  agent default' in text
    assert 'fork #1 finished in' in text
    assert f'Continue it with /resume {record.session_id}' in text


async def test_fork_without_history_starts_fresh_with_model_override(tmp_path: Path) -> None:
    model, output = Model(), io.StringIO()
    shell = shell_for(tmp_path, model, output)
    await shell.commands.execute_async('/fork @test hello')
    (record,) = shell.forks.records
    await record.task
    assert model.seen == {}  # The deprecated `@test` replaced the agent's FunctionModel.
    assert record.model == 'test'
    assert 'success (no tool calls)' in output.getvalue()


async def test_a_dollar_word_that_names_no_model_stays_in_the_prompt(tmp_path: Path) -> None:
    model, output = Model(), io.StringIO()
    shell = shell_for(tmp_path, model, output)
    await shell.commands.execute_async('/fork $HOME is wrong here, fix it')
    (record,) = shell.forks.records
    await record.task
    assert (record.model, model.seen) == ('agent default', {'$HOME is wrong here, fix it': 1})


async def test_snapshot_failure_forks_fresh(tmp_path: Path) -> None:
    model, output = Model(), io.StringIO()
    console = Console(file=output, width=200)

    def broken() -> list[ModelMessage]:
        raise RuntimeError('no history')

    async def spawn(_: str | None, history: Sequence[ModelMessage]) -> Session[None, str]:
        return Session(Agent(FunctionModel(stream_function=model.respond)), deps=None, message_history=history)

    forks = Forks(console=console, history=broken, spawn=spawn)
    await forks.fork_command(['hello'])
    (record,) = forks.records
    await record.task
    assert "couldn't copy the current conversation" in output.getvalue()
    assert model.seen == {'hello': 1}
    assert record.session_id is None
    assert 'Continue it with' not in output.getvalue()


async def test_cancel_status_and_failures(tmp_path: Path) -> None:
    model, output = Model(), io.StringIO()
    shell = shell_for(tmp_path, model, output)
    execute = shell.commands.execute_async

    assert await execute('/forks') == 'No forks yet. Start one with /fork [$model] PROMPT.'
    assert await execute('/fork') == (
        'Nothing to fork yet. Send a prompt first, or use /fork [$model] PROMPT to run in the background.'
    )
    assert (
        await Forks(console=Console(file=io.StringIO()), history=lambda: [], spawn=shell.fork_session).fork_command([])
        == USAGE
    )
    with pytest.raises(ValueError, match='Fork what'):
        await execute('/fork @test')

    await execute('/fork block')
    await execute('/fork explode')
    await model.started.wait()
    first, second = shell.forks.records
    await asyncio.gather(second.task)
    assert second.status == 'failed'
    assert 'fork #2 failed after' in output.getvalue()
    assert 'provider down' in output.getvalue()
    assert 'second line' not in output.getvalue()

    assert await execute('/forks') == '1 running, 1 failed'
    assert 'block' in output.getvalue()
    with pytest.raises(ValueError, match='Usage: /forks'):
        await execute('/forks now')

    with pytest.raises(ValueError, match="'x' is not a fork id"):
        await execute('/fork cancel x')
    with pytest.raises(ValueError, match='No fork #9'):
        await execute('/fork cancel 9')
    assert await execute('/fork cancel 1') == 'Cancelling fork #1...'
    await asyncio.gather(first.task, return_exceptions=True)
    assert first.status == 'cancelled'
    assert 'fork #1 cancelled after' in output.getvalue()
    assert await execute('/fork cancel 1') == 'fork #1 already cancelled.'
    assert await execute('/forks') == '1 failed, 1 cancelled'


async def test_output_waits_while_busy(tmp_path: Path) -> None:
    model, output = Model(), io.StringIO()
    shell = shell_for(tmp_path, model, output)
    forks = shell.forks
    async with forks.busy():
        async with forks.busy():
            await forks.fork_command(['hello'])
            (record,) = forks.records
            while record.status == 'running':
                await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert 'FORK #1 RESPONSE' not in output.getvalue()
        assert forks.cancel_running() == 0
    await record.task
    assert 'FORK #1 RESPONSE' in output.getvalue()


async def test_notices_wait_while_busy(tmp_path: Path) -> None:
    model, output = Model(), io.StringIO()
    shell = shell_for(tmp_path, model, output)
    forks = shell.forks
    async with forks.busy():
        await forks.fork_command(['block'])
        await forks.fork_command(['explode'])
        await model.started.wait()
        first, second = forks.records
        await asyncio.gather(second.task)
        assert forks.cancel('1') == 'Cancelling fork #1...'
        await asyncio.gather(first.task, return_exceptions=True)
        assert (first.status, second.status) == ('cancelled', 'failed')
        assert 'fork #' not in output.getvalue()
    text = output.getvalue()
    assert 'fork #2 failed after' in text
    assert 'fork #1 cancelled after' in text


async def test_quiet_waits_for_every_turn_and_command(tmp_path: Path) -> None:
    shell = shell_for(tmp_path, Model(), io.StringIO())
    forks = shell.forks
    entered: list[str] = []

    async def notice() -> None:
        async with forks.quiet():
            entered.append('notice')

    async with anyio.create_task_group() as tasks:
        async with forks.busy():
            tasks.start_soon(notice)
            await anyio.wait_all_tasks_blocked()
        # The notice wakes as the first command ends, but another has claimed the terminal by then.
        async with forks.busy():
            await anyio.wait_all_tasks_blocked()
            assert entered == []
    assert entered == ['notice']


async def test_announcements_own_the_terminal(tmp_path: Path) -> None:
    model, output = Model(), io.StringIO()
    shell = shell_for(tmp_path, model, output)
    forks = shell.forks
    async with forks.busy():
        await forks.fork_command(['one'])
        await forks.fork_command(['two'])
        first, second = forks.records
        while 'running' in (first.status, second.status):
            await asyncio.sleep(0)
    # Idle wakes both forks, but a command claims the terminal before either takes the lock.
    async with forks.busy():
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert 'FORK #' not in output.getvalue()
    await asyncio.gather(first.task, second.task)
    text = output.getvalue()
    # Announcements run one at a time: each banner is followed by its own finished line.
    blocks = sorted((text.index(f'FORK #{n} RESPONSE'), text.index(f'fork #{n} finished')) for n in (1, 2))
    assert blocks[0][1] < blocks[1][0]


async def test_structured_output_prints_as_is() -> None:
    output = io.StringIO()

    async def spawn(_: str | None, history: Sequence[ModelMessage]) -> Session[None, list[int]]:
        return Session(Agent(TestModel(), output_type=list[int]), deps=None)

    forks = Forks(console=Console(file=output, width=200), history=lambda: [], spawn=spawn)
    await forks.fork_command(['numbers'])
    (record,) = forks.records
    await record.task
    text = output.getvalue()
    assert 'FORK #1 RESPONSE' in text
    assert '\n[0]\n' in text


async def test_first_forks_on_a_new_database_all_run(tmp_path: Path) -> None:
    """Concurrent first connections to a brand-new store can fail on its WAL switch, so `/fork` opens it first."""
    model, output = Model(), io.StringIO()
    shell = shell_for(tmp_path, model, output)
    conversations = shell.session.conversations
    assert conversations is not None
    assert not conversations.database.exists()
    await shell.commands.execute_async('/fork one')
    # The fork has not run yet, and the command has already switched the new store to WAL.
    assert model.seen == {}
    with closing(sqlite3.connect(f'{conversations.database.as_uri()}?mode=ro', uri=True)) as connection:
        assert connection.execute('PRAGMA journal_mode').fetchone() == ('wal',)
    for prompt in ('two', 'three'):
        await shell.commands.execute_async(f'/fork {prompt}')
    await asyncio.gather(*(record.task for record in shell.forks.records))
    assert [record.status for record in shell.forks.records] == ['done', 'done', 'done'], output.getvalue()


async def test_forks_fire_turn_hooks() -> None:
    model, output = Model(), io.StringIO()
    events: list[HostEvent] = []

    async def fire(event: HostEvent) -> None:
        events.append(event)
        if isinstance(event, TurnStart) and event.text == 'forbidden':
            event.cancel('policy says no')
        elif isinstance(event, TurnStart) and event.text == 'draft':
            event.text = 'rewritten'
        elif isinstance(event, TurnStart) and event.text == 'broken hook':
            raise RuntimeError('hook broke')

    async def spawn(_: str | None, history: Sequence[ModelMessage]) -> Session[None, str]:
        return Session(Agent(FunctionModel(stream_function=model.respond)), deps=None)

    forks = Forks(console=Console(file=output, width=200), history=lambda: [], spawn=spawn, fire=fire)
    with pytest.raises(ValueError, match='Fork cancelled by a plugin: policy says no'):
        await forks.fork_command(['forbidden'])
    with pytest.raises(RuntimeError, match='hook broke'):
        await forks.fork_command(['broken hook'])
    assert forks.records == ()
    await forks.fork_command(['draft'])
    await forks.fork_command(['explode'])
    await forks.fork_command(['block'])
    await model.started.wait()
    done, failed, blocked = forks.records
    assert done.prompt == 'rewritten'
    await asyncio.gather(done.task, failed.task)
    forks.cancel('3')
    await asyncio.gather(blocked.task, return_exceptions=True)
    assert 'rewritten' in model.seen
    ends = {event.text: event for event in events if isinstance(event, TurnEnd)}
    assert ends['rewritten'].outcome == 'completed'
    assert ends['rewritten'].result is not None
    assert ends['explode'].outcome == 'failed'
    assert isinstance(ends['explode'].error, RuntimeError)
    assert ends['block'].outcome == 'cancelled'
    # A refused fork still closes its turn, as a refused foreground turn does.
    assert ends['forbidden'].outcome == 'cancelled'
    assert ends['broken hook'].outcome == 'failed'
    # Each fork that ran ends with `fork_end` too, after its `turn_end`, so a plugin such as `web` can show it.
    fork_ends = {event.fork.id: event for event in events if isinstance(event, ForkEnd)}
    assert [(fork_ends[n].fork.prompt, fork_ends[n].fork.status) for n in (1, 2, 3)] == [
        ('rewritten', 'done'),
        ('explode', 'failed'),
        ('block', 'cancelled'),
    ]
    assert fork_ends[1].output == '**answer** to rewritten' and fork_ends[1].error is None
    assert fork_ends[2].output is None and str(fork_ends[2].error) == 'provider down\nsecond line'
    assert fork_ends[3].output is None and fork_ends[3].error is None
    assert events.index(fork_ends[1]) == events.index(ends['rewritten']) + 1
    assert forks.listing() == tuple(fork_ends[n].fork for n in (1, 2, 3))
    assert forks.listing()[0] == ForkInfo(
        id=1, model='agent default', prompt='rewritten', status='done', elapsed=done.elapsed or 0, session_id=None
    )
    assert isinstance(ends['broken hook'].error, RuntimeError)


async def test_live_rows_follow_each_fork() -> None:
    model, output = Model(), io.StringIO()
    second_ended = asyncio.Event()

    async def fire(event: HostEvent) -> None:
        if isinstance(event, ForkEnd) and event.fork.id == 2:
            second_ended.set()

    async def spawn(_: str | None, history: Sequence[ModelMessage]) -> Session[None, str]:
        return Session(Agent(FunctionModel(stream_function=model.respond)), deps=None)

    forks = Forks(console=Console(file=output, width=200), history=lambda: [], spawn=spawn, fire=fire)
    assert forks.rows('*') == ()
    async with forks.busy():
        await forks.fork_command(['block'])
        await forks.fork_command(['hello'])
        await model.started.wait()
        # Fork #2 may finish before or after fork #1 reaches the model; `ForkEnd` follows its `done`.
        await second_ended.wait()
        running, finished = forks.records
        first, second = (Text.from_ansi(row).plain for row in forks.rows('*'))
        assert first.startswith(' FORK #1  agent default  * 00:0')
        assert first.endswith('starting')
        assert second.startswith(' FORK #2  agent default  \u2713 00:0')
        assert second.endswith('done, prints after this turn')
    # Announcing takes the terminal lock, and acquiring it is a checkpoint.
    with anyio.fail_after(5):
        while not finished.announced:
            await asyncio.sleep(0)
    assert [Text.from_ansi(row).plain[:9] for row in forks.rows('*')] == [' FORK #1 ']
    for activity in ('thinking', 'tool: grep', 'running: grep', 'responding', 'working'):
        running.progress.activity = activity
        assert Text.from_ansi(forks.rows('*')[0]).plain.endswith(activity)
    forks.cancel('1')
    await asyncio.gather(running.task, return_exceptions=True)
    assert forks.rows('*') == ()


async def test_stream_events_drive_the_activity(tmp_path: Path) -> None:
    model, output = Model(), io.StringIO()
    forks = shell_for(tmp_path, model, output).forks
    await forks.fork_command(['hello'])
    (record,) = forks.records
    await record.task
    assert record.progress.activity == 'responding'


@pytest.mark.parametrize(
    ('height', 'panel_rows'),
    [
        (12, ['row 0', 'row 1', '+3 more']),
        (8, ['row 0', '+4 more']),
        (7, ['+5 more']),
        (6, []),
    ],
)
def test_editor_paints_fork_rows_above_the_rule(height: int, panel_rows: list[str]) -> None:
    rows = [f'row {index}' for index in range(5)]
    seen: list[str] = []

    def panel(glyph: str) -> list[str]:
        seen.append(glyph)
        return rows

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        live = LivePrompt(
            console=Console(file=io.StringIO(), force_terminal=True, width=40, height=height),
            commands=Commands(),
            history=InMemoryHistory(),
            images=ImageInput(),
            interrupts=Interrupts(),
            toolbar=lambda: [('', 'ready')],
            clock=lambda: 0.0,
            panel=panel,
        )
        plain = [Text.from_ansi(row).plain for row in live.frame()]
    assert seen == [BUILTIN_SPINNERS[DEFAULT_SPINNER].frames[0]]
    # The surface keeps `height - 2` rows, so fork rows give way before the title, draft, rule, and footer.
    assert len(plain) <= height - 2
    assert plain[: len(panel_rows)] == panel_rows
    assert plain[len(panel_rows)].startswith('\u2500')


async def test_a_fork_that_cannot_start_closes_its_turn() -> None:
    events: list[HostEvent] = []

    async def fire(event: HostEvent) -> None:
        events.append(event)

    async def spawn(model: str | None, history: Sequence[ModelMessage]) -> Session[None, str]:
        raise ValueError(f'Unknown model {model}')

    forks = Forks(console=Console(file=io.StringIO()), history=lambda: [], spawn=spawn, fire=fire)
    with pytest.raises(ValueError, match='Unknown model nope'):
        await forks.fork_command(['$nope hello'])
    assert forks.records == ()
    start, end = events
    assert isinstance(start, TurnStart)
    assert isinstance(end, TurnEnd)
    assert (end.text, end.outcome, str(end.error)) == ('hello', 'failed', 'Unknown model nope')


def test_completion(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', 'test')
    shell = create_shell(
        Agent('test'),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    forks = shell.forks
    assert list(forks.complete([''])) == ['cancel', *(f'${name}' for name in store.models())]
    assert list(forks.complete(['$test', ''])) == []


class Script:
    def __init__(self, steps: list[str | Callable[[], Awaitable[str]]]) -> None:
        self.steps = steps

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        steps = self.steps

        class Prompt(Generic[PromptT]):
            def __init__(self, **kwargs: object) -> None:
                self.app = self
                self.on_reset: Event[Prompt[PromptT]] = Event(self)

            async def prompt_async(self, label: str, **kwargs: object) -> str:
                step = steps.pop(0)
                return step if isinstance(step, str) else await step()

        monkeypatch.setattr('pydantic_ai_pax.ui.prompt.terminal.PromptSession', Prompt)


async def test_a_background_fork_save_cannot_prune_the_foreground_pending_write_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork saving mid-turn must not prune the foreground's pending write: its reloaded turn still carries the diff.

    Not a VCR test: `FunctionModel` drives the turn, with no provider request to record.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'a.py').write_text('b\n', encoding='utf-8')
    output = io.StringIO()

    async def turns(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield 'Done.'
        else:
            yield {
                0: DeltaToolCall(
                    name='write_file', json_args=json.dumps({'path': 'a.py', 'content': 'z\n'}), tool_call_id='w1'
                )
            }

    class ForkSave(AbstractCapability[None]):
        async def on_event(self, ctx: RunContext[None], *, event: AgentStreamEvent) -> None:
            # The fork's save lands once the foreground has recorded the write, before it commits it.
            if isinstance(event, FunctionToolResultEvent) and self.child and self.child.write_diffs:
                self.child.write_diffs.commit(self.child.messages)

        child: Session[None, str] | None = None

    listener = ForkSave()
    shell = create_shell(
        Agent(
            FunctionModel(stream_function=turns),
            deps_type=type(None),
            capabilities=[FileSystem(root_dir=tmp_path), listener],
        ),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=200),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    listener.child = await shell.fork_session(None, [])
    shell.session.plugins = shell.run_plugins()
    result = await shell.session.prompt('overwrite a.py')
    # Forking after the write turn: a full fork keeps the committed diff, a truncated one drops the write.
    assert shell.session.write_diffs is not None
    committed = shell.session.write_diffs.committed_entries()
    assert 'w1' in committed
    full = await shell.fork_session(None, list(shell.session.messages))
    assert full.write_diffs is not None
    assert full.write_diffs.committed_entries() == committed, 'a full fork keeps the committed write diffs'
    truncated = await shell.fork_session(None, list(shell.session.messages)[:2])
    assert truncated.write_diffs is not None
    assert truncated.write_diffs.committed_entries() == {}, 'a fork without the write drops its diff'
    [return_part] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_call_id == 'w1'
    ]
    # The live result carries no diff; the committed entries hold it for transcripts.
    assert return_part.metadata is None
    assert shell.session.write_diffs is not None
    assert 'w1' in shell.session.write_diffs.committed_entries()
    assert listener.child.write_diffs is not None
    assert listener.child.write_diffs.committed_entries() == {}


async def test_cancelled_turn_takes_forks_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, output = Model(), io.StringIO()

    async def after_fork_started() -> str:
        await model.started.wait()
        return 'cancel me'

    Script(['/fork block', after_fork_started, '/exit']).install(monkeypatch)
    await chat(
        Agent(FunctionModel(stream_function=model.respond)),
        deps=None,
        console=Console(file=output, width=200),
        store=SettingsStore(tmp_path / 'config.db'),
    )
    text = output.getvalue()
    assert 'Interrupted. Type what to do instead.' in text
    assert 'Cancelled 1 running fork(s) with the turn.' in text
    assert 'fork #1 cancelled after' in text


async def test_shell_passthrough_holds_fork_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, output = Model(), io.StringIO()
    # Events, not timed polling: on a slow runner the fork had not finished, or announced, within the polls (#19259).
    finished, announced = asyncio.Event(), asyncio.Event()
    finish, announce = Forks[None, str]._finish, Forks[None, str]._announce  # pyright: ignore[reportPrivateUsage]

    def finishing(self: Forks[None, str], fork_id: int, status: ForkStatus, session: Session[None, str]) -> ForkRecord:
        record = finish(self, fork_id, status, session)
        finished.set()
        return record

    async def announcing(self: Forks[None, str], record: ForkRecord, output: str) -> None:
        await announce(self, record, output)
        announced.set()

    monkeypatch.setattr(Forks, '_finish', finishing)
    monkeypatch.setattr(Forks, '_announce', announcing)

    async def after_fork_started() -> str:
        await model.started.wait()
        return '!make test'

    async def run_shell_command(
        command: str, *, console: Console, interrupts: object, cwd: Path, **kwargs: object
    ) -> list[UserPromptPart]:
        # The fork finishes while the command owns the terminal; its output must wait.
        model.release.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await finished.wait()
        # Every other task has gone as far as it can: the fork waits for the terminal.
        await anyio.wait_all_tasks_blocked()
        assert 'FORK #1' not in output.getvalue()
        console.print(f'ran {command}')
        return [UserPromptPart(f'ran {command}')]

    monkeypatch.setattr('pydantic_ai_pax.runtime.session_runtime.run_shell_command', run_shell_command)

    async def after_command() -> str:
        # Idle again: the held banner prints before the next prompt returns.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await announced.wait()
        return '/exit'

    Script(['/fork block', after_fork_started, after_command]).install(monkeypatch)
    await chat(
        Agent(FunctionModel(stream_function=model.respond)),
        deps=None,
        console=Console(file=output, width=200),
        store=SettingsStore(tmp_path / 'config.db'),
    )
    text = output.getvalue()
    assert text.index('ran make test') < text.index('FORK #1 RESPONSE')


async def test_exit_cancels_running_forks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, output = Model(), io.StringIO()

    async def after_fork_started() -> str:
        await model.started.wait()
        return '/exit'

    Script(['/fork block', after_fork_started]).install(monkeypatch)
    await chat(
        Agent(FunctionModel(stream_function=model.respond)),
        deps=None,
        console=Console(file=output, width=200),
        store=SettingsStore(tmp_path / 'config.db'),
    )
    assert 'fork #1 cancelled after' in output.getvalue()


async def test_fork_retries_a_locked_end_of_turn_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A `/fork` whose end-of-turn save is locked out retries it before finishing, saving the full turn."""
    monkeypatch.setattr(conversations_store, '_BUSY_TIMEOUT_SECONDS', 0.01)
    output = io.StringIO()
    other: sqlite3.Connection | None = None

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        assert other is not None
        # Hold the database lock as the fork's turn ends; release it once that save fails so the retry saves.
        await anyio.to_thread.run_sync(other.execute, 'BEGIN IMMEDIATE')
        yield 'forked answer'

    shell = create_shell(
        Agent(FunctionModel(stream_function=respond)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=200),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    conversations = shell.session.conversations
    assert conversations is not None
    other = sqlite3.connect(conversations.database, isolation_level=None, check_same_thread=False)
    real_save = conversations.save
    locked_once = False

    async def save_then_unlock(
        *, summary: ConversationSummary, messages: Sequence[ModelMessage]
    ) -> ConversationSummary:
        nonlocal locked_once
        try:
            return await real_save(summary=summary, messages=messages)
        except sqlite3.OperationalError:
            locked_once = True
            await anyio.to_thread.run_sync(other.execute, 'COMMIT')
            raise

    monkeypatch.setattr(conversations, 'save', save_then_unlock)
    try:
        await shell.commands.execute_async('/fork check this')
        (record,) = shell.forks.records
        await record.task
    finally:
        other.close()
        await shell.close('exit')

    assert locked_once
    assert record.status == 'done'
    assert record.session_id is not None
    saved = await conversations.get(conversation_id=record.session_id)
    assert saved.summary.outcome == 'completed'
    assert len(saved.messages) == 2
    assert 'forked answer' in output.getvalue()


@pytest.mark.parametrize('result', [MenuResult(cancelled=True), MenuResult(), pick(None)])
async def test_fork_conversation_cancel_leaves_session_unchanged(tmp_path: Path, result: MenuResult) -> None:
    session = saved_session(tmp_path)
    await session.prompt('first')
    before_id, before_messages = session.conversation_id, session.messages
    script = MenuScript(lists=[result], choices=[], texts=[])
    assert await fork_conversation(session, runners=script.runners) == 'No changes.'
    assert session.conversation_id == before_id
    assert session.messages == before_messages


async def test_fork_conversation_notices_and_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='Session persistence is not configured'):
        await fork_conversation(Session(Agent(TestModel()), deps=None))

    unsaved = saved_session(tmp_path)
    unsaved.replace_messages([ModelRequest(parts=[UserPromptPart('seed')])])
    seed_point = ForkPoint(turn=1, message_count=1, prompt='seed', response='', current=True)
    notice = await fork_conversation(
        unsaved, runners=MenuScript(lists=[pick(seed_point)], choices=[], texts=[]).runners
    )
    assert f'Forked into {unsaved.conversation_id} (1 message).' == notice
    assert 'Return to the original' not in notice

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
        compacted_session, runners=MenuScript(lists=[pick(compacted_point)], choices=[], texts=[]).runners
    )
    assert notice == (
        f'Forked into {compacted_session.conversation_id} (2 of 4 messages). '
        f'Return to the original with /resume {original_id}. '
        'Files and tool side effects were not undone.'
    )

    full_point = ForkPoint(turn=0, message_count=2, prompt='', response='old', current=True)
    parent_id = compacted_session.conversation_id
    full_notice = await fork_conversation(
        compacted_session, runners=MenuScript(lists=[pick(full_point)], choices=[], texts=[]).runners
    )
    assert full_notice == (
        f'Forked into {compacted_session.conversation_id} (2 messages). '
        f'Return to the original with /resume {parent_id}.'
    )


async def test_slash_fork_command_end_to_end_and_without_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = io.StringIO()
    shell = create_shell(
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
    try:
        await shell.session.prompt('first question')
        await shell.session.prompt('second question')
        original_id = shell.session.conversation_id
        original_messages = shell.session.messages
        assert len(original_messages) == 4

        with without_terminal('/fork'):
            with pytest.raises(ValueError, match='/fork opens a terminal menu or prompt'):
                await shell.commands.execute_async('/fork')
        assert shell.session.conversation_id == original_id

        turn_1 = fork_points(original_messages)[0]
        script = MenuScript(lists=[pick(turn_1)], choices=[], texts=[])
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
        assert 'first question' in output.getvalue()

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


@pytest.mark.parametrize(
    ('prompt', 'failing_hook'),
    [('block', None), ('draft', ForkEnd), ('explode', TurnEnd)],
    ids=['cancelled', 'fork-end-hook-failed', 'turn-end-hook-failed-after-a-failed-prompt'],
)
async def test_an_ended_fork_closes_its_models_and_keeps_no_session_alive(
    prompt: str,
    failing_hook: type[HostEvent] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not a VCR test: it checks what an ended fork still keeps alive, which a cassette cannot show."""
    model = Model()
    sessions: list[weakref.ref[Session[None, str]]] = []
    closed: list[str] = []

    async def spawn(_: str | None, history: Sequence[ModelMessage]) -> Session[None, str]:
        session = Session(Agent(FunctionModel(stream_function=model.respond)), deps=None)
        sessions.append(weakref.ref(session))
        close = session.close_models

        async def close_models() -> None:
            closed.append(prompt)
            await close()

        monkeypatch.setattr(session, 'close_models', close_models)
        return session

    async def fire(event: HostEvent) -> None:
        if failing_hook is not None and isinstance(event, failing_hook):
            raise RuntimeError('hook broke')

    forks = Forks(console=Console(file=io.StringIO()), history=lambda: [], spawn=spawn, fire=fire)
    await forks.fork_command([prompt])
    (record,) = forks.records
    if prompt == 'block':
        await model.started.wait()
        forks.cancel('1')
    # Recorded without the exception: a captured log record would keep its traceback, and so the session.
    logged: list[str] = []

    def log(message: str, *args: object) -> None:
        logged.append(message % args)

    monkeypatch.setattr(logging.getLogger(forks_module.__name__), 'exception', log)
    await asyncio.gather(record.task, return_exceptions=True)
    assert logged == ([] if failing_hook is None else ['fork #1 failed reporting its end'])
    monkeypatch.undo()
    # AnyIO can deliver `Session._user_instructions`' result before its worker drops the call.
    # Reusing the worker guarantees its preceding work item has been released.
    await anyio.to_thread.run_sync(lambda: None)
    gc.collect()
    assert sessions[0]() is None
    assert closed == [prompt]


class SlowForkEnd(Plugin):
    """Yields once during each `fork_end`, as a plugin saving state would."""

    ends: ClassVar[list[ForkEnd]] = []

    async def on_fork_end(self, event: ForkEnd) -> None:
        await anyio.lowlevel.checkpoint()
        self.ends.append(event)


@pytest.mark.parametrize(
    ('prompt', 'fork_ends'),
    [
        ('block', ['cancelled']),
        pytest.param('stubborn', [], id='close timeout cuts off a fork that swallows cancellation'),
    ],
)
async def test_cancelled_loop_lets_forks_finish_their_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt: str, fork_ends: list[str]
) -> None:
    """A cancelled `SessionRuntime.loop` lets forks run `fork_end` and `terminal.ended`, bounded by `_CLOSE_TIMEOUT`.

    Not VCR: in-process cancellation of a `FunctionModel` fork, with no provider request to record.
    """
    if not fork_ends:
        monkeypatch.setattr('pydantic_ai_pax.runtime.forks._CLOSE_TIMEOUT', 0)
    monkeypatch.setattr(SlowForkEnd, 'ends', [])
    model, output = Model(), io.StringIO()
    shell = create_shell(
        Agent(FunctionModel(stream_function=model.respond)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=200),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[PluginSettings(id='slow', factory='tests.pax.test_forks:SlowForkEnd')],
        project=ProjectSettings(),
        headless=True,
    )
    try:
        await shell.loader.load_all()
        await shell.commands.execute_async(f'/fork {prompt}')
        await model.started.wait()
        (record,) = shell.forks.records

        reading = anyio.Event()

        async def read_until_cancelled() -> str:
            reading.set()
            await anyio.sleep_forever()
            raise AssertionError  # pragma: no cover

        ended: list[str] = []

        class Ended:
            def ended(self, runtime: object, reason: str) -> None:
                ended.append(reason)

        monkeypatch.setattr(shell, '_read_loop', read_until_cancelled)
        monkeypatch.setattr(shell, 'terminal', Ended())
        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                tg.start_soon(shell.loop)
                await reading.wait()
                scope.cancel()
        assert record.task.done() and record.status == 'cancelled'
        assert [end.fork.status for end in SlowForkEnd.ends] == fork_ends
        assert ended == ['error']
    finally:
        await shell.close('exit')


@dataclass
class Unprintable:
    def __str__(self) -> str:
        return 'first\x1bc\x9b\r\nsecond'


async def test_structured_output_escapes_control_characters() -> None:
    output = io.StringIO()

    def finish() -> Unprintable:
        return Unprintable()

    async def spawn(_: str | None, history: Sequence[ModelMessage]) -> Session[None, Unprintable]:
        return Session(Agent(TestModel(), output_type=finish), deps=None)

    forks = Forks(console=Console(file=output, width=200), history=lambda: [], spawn=spawn)
    await forks.fork_command(['finish'])
    (record,) = forks.records
    await record.task
    assert '\nfirst\\x1bc\\x9b\nsecond\n' in output.getvalue()

"""Plugins learn which assistant text the user selected in the live transcript.

Not VCR tests: no model request is involved. The pure helpers (`source_span`, `flow_rows`, `Session.locate_part`) are
unit tests of edge cases the painted-screen tests cannot place on purpose, and the rest drive the live prompt and
shell in process.
"""

import asyncio
import copy
import io
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import IO, ClassVar

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, PartEndEvent, PartStartEvent, TextPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    Transcript,
    TranscriptBlock,
    TranscriptSelection,
)
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins, handling
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.prompt.prompt_selection import flow_rows
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.source_span import source_span
from pydantic_ai_pax.ui.rendering.compact_renderer import CompactStreamRenderer
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.surface_terminal import SurfaceTerminal
from tests.pax.test_live_prompt import editor
from tests.pax.test_prompt_surface import drag, press, release
from tests.pax.test_terminal_focus import Desk, settle


def plugin(cls: type[Plugin]) -> PluginSettings:
    """A built-in declaration of `cls`, named for it."""
    return PluginSettings(id=cls.__name__.lower(), factory=f'{__name__}:{cls.__name__}')


class Selections(Plugin):
    """Keeps its host and every selection it hears of."""

    hosts: ClassVar[list[PluginHost[None]]] = []
    heard: ClassVar[list[TranscriptSelection]] = []
    selected: ClassVar[anyio.Event]
    expected: ClassVar[int] = 1

    async def on_session_start(self, event: SessionStart) -> None:
        self.hosts.append(self.host)

    async def on_transcript_selection(self, event: TranscriptSelection) -> None:
        self.heard.append(event)
        if len(self.heard) >= self.expected:
            self.selected.set()


@pytest.mark.parametrize(
    ('source', 'selected', 'preceding', 'expected'),
    [
        ('Run the **migration** behind a flag.', 'the migration behind', 'Run ', 'the **migration** behind'),
        (
            'See [the docs](https://example.com/a) first',
            'the docs first',
            'See ',
            'the docs](https://example.com/a) first',
        ),
        ('go on, then go on', 'go on', '', 'go on'),
        ('go on, then go on', 'go on', 'go on, then ', 'go on'),
        ('one two', 'absent', '', None),
        ('one two', ' -- ', '', None),
        ('one two', 'one three', '', None),
        ('[go](go) go', 'go', 'go ', 'go'),
        ('\\[x](y) z', 'y z', '', 'y) z'),
        ('[[ab]( cd]( ef', 'ab cd ef', '', 'ab]( cd]( ef'),
        ('See [the docs][1] first', 'the docs first', '', 'the docs][1] first'),
        ('[a [b][c]](https://example.com) example', 'a b example', '', 'a [b][c]](https://example.com) example'),
        ('See [docs](first) first now', 'first now', 'See docs ', 'first now'),
        ('a [b](c) d [e](f) b', 'b', 'a b d e ', 'b'),
        ('a [b](c d', 'c', '', 'c'),
        ('alpha unrelated beta\n\nalpha beta', 'alpha beta', 'alpha unrelated beta', 'alpha beta'),
        (
            'See [the docs](http://x.example/a) first, and the docs first.',
            'the docs first',
            'See ',
            'the docs](http://x.example/a) first',
        ),
        (
            'See [the docs](http://x.example/a) first, and the docs first.',
            'the docs first',
            'See the docs first, and ',
            'the docs first',
        ),
    ],
)
def test_source_span(source: str, selected: str, preceding: str, expected: str | None) -> None:
    found = source_span(source, selected=selected, preceding=preceding)
    assert (None if found is None else source[found[0] : found[1]]) == expected


@pytest.mark.parametrize(
    'source',
    [
        'x\n```\nvalue = "[label](target)"\n```\ny target',
        'x `[label](target)` y target',
        'x\n~~~\nvalue = "[label](target)"',
        'x\n```\n~~~\n[a](target)\n```\ny target',
    ],
)
def test_link_syntax_inside_code_hides_nothing(source: str) -> None:
    first = source.index('target')
    assert source_span(source, selected='target', preceding='') == (first, first + len('target'))


def test_source_span_tells_repeats_apart() -> None:
    assert source_span('go on, then go on', selected='go on', preceding='go on, then') == (12, 17)


def test_a_block_is_hashable_and_equal_for_the_same_part_of_the_same_response() -> None:
    response, other = ModelResponse(parts=[TextPart('same')]), ModelResponse(parts=[TextPart('same')])
    block = TranscriptBlock(response=response, part_index=0)
    assert block == TranscriptBlock(response=response, part_index=0)
    assert block != TranscriptBlock(response=other, part_index=0), 'an equal response is another answer'
    assert block != TranscriptBlock(response=response, part_index=1)
    assert block != 'not a block'
    marks: dict[TranscriptBlock, str] = {block: 'liked'}
    assert marks[TranscriptBlock(response=response, part_index=0)] == 'liked'
    selection = TranscriptSelection(block=block, start=0, end=4)
    assert {selection: 1}[TranscriptSelection(block=block, start=0, end=4)] == 1


def test_locate_part_prefers_the_part_itself() -> None:
    first, second = TextPart('same'), TextPart('same')
    messages: list[ModelMessage] = [
        ModelRequest.user_text_prompt('hi'),
        ModelResponse(parts=[first]),
        ModelResponse(parts=[second]),
    ]
    session = Session(Agent(TestModel()), deps=None)
    session.replace_messages(messages)
    assert session.locate_part(first) == (messages[1], 0)
    assert session.locate_part(TextPart('same')) == (messages[2], 0), 'an equal part names the latest response'
    assert session.locate_part(TextPart('other')) is None


def test_locate_part_finds_a_replayed_part_in_resumed_messages() -> None:
    saved: list[ModelMessage] = [ModelRequest.user_text_prompt('hi'), ModelResponse(parts=[TextPart('answer')])]
    resumed = copy.deepcopy(saved)
    session = Session(Agent(TestModel()), deps=None)
    session.replace_messages(resumed)
    replayed = saved[1].parts[0]
    assert isinstance(replayed, TextPart)
    assert session.locate_part(replayed) == (resumed[1], 0), 'a replayed part is a copy, so equality finds it'


@pytest.mark.parametrize('renderer_type', [StreamRenderer, CompactStreamRenderer])
async def test_a_drag_over_an_answer_reaches_the_plugin(tmp_path: Path, renderer_type: type[StreamRenderer]) -> None:
    Selections.hosts.clear()
    Selections.heard.clear()
    Selections.selected = anyio.Event()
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
        builtin_plugins=[plugin(Selections)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    [host] = Selections.hosts

    answer = TextPart('Run the **migration** behind a flag.')
    shell.session.replace_messages([ModelResponse(parts=[answer])])
    renderer = renderer_type(console, stop_loading=lambda: None, smooth=False)
    await renderer.on_stream_event(PartStartEvent(index=0, part=answer))
    assert host.transcript_blocks() == [], 'a part still streaming is not listed'
    await renderer.on_stream_event(PartEndEvent(index=0, part=answer))
    await renderer.finish()
    surface.paint(('> ',))

    [block] = host.transcript_blocks()
    assert block.part is answer and block.part_index == 0

    row = next(index for index, line in enumerate(terminal.lines()) if 'migration' in line)
    line = terminal.lines()[row]
    surface.transcript_key('mouse', press(line.index('the') + 1, row + 1))
    surface.transcript_key('mouse', drag(line.index('behind') + 3, row + 1))
    assert surface.transcript_key('mouse', release(line.index('behind') + 3, row + 1))
    shell.select(surface.selected_spans)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await Selections.selected.wait()
    [selection] = Selections.heard
    assert selection.block == block
    assert selection.text == 'the **migration** behind'
    await shell.loader.close('exit')


def source_render(*, source: str, width: int) -> str:
    return f'{source}\n'


async def test_the_editor_reports_a_selection() -> None:
    reported: list[Sequence[tuple[TextPart, int, int]]] = []
    done = anyio.Event()

    def hear(spans: Callable[[], Sequence[tuple[TextPart, int, int]]]) -> None:
        reported.append(spans())
        done.set()

    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, pipe, _):
        live.selected = hear
        answer = TextPart('alpha beta')
        # Narrower than the panel, so painting renders the block again.
        block = live.output.transcript.markdown(render=source_render, width=40)
        block.write('alpha beta\n')
        block.extend('alpha beta')
        block.part = answer
        live.paint()
        pipe.send_text(press(1, 1) + drag(4, 1) + release(4, 1))
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await done.wait()
    assert reported == [[(answer, 0, 5)]]


def test_a_host_without_a_live_transcript_lists_no_blocks() -> None:
    assert (
        PluginHost[None](name='selections', console=Console(file=io.StringIO()), settings={}).transcript_blocks() == ()
    )


def test_selections_that_name_no_part_report_nothing() -> None:
    terminal = SurfaceTerminal(width=80, height=12)
    surface = PromptSurface(output=terminal, size=lambda: (80, 12))
    surface.full_screen = True
    assert surface.selected_spans() == [], 'nothing is painted yet'
    surface.write('plain output\n')
    block = surface.markdown(render=source_render, width=80)
    block.write('rendered words\n')
    block.extend('rendered words')
    block.part = TextPart('something else')
    surface.paint(('> ',))
    assert surface.selected_spans() == [], 'nothing is selected'
    for row in (1, 2):
        surface.transcript_key('mouse', press(1, row))
        surface.transcript_key('mouse', drag(8, row))
        surface.transcript_key('mouse', release(8, row))
        assert surface.selected_spans() == [], 'plain output has no part, and the words are not in the source'


@pytest.mark.parametrize('plugins', [[], [plugin(Selections)]])
async def test_select_ignores_what_no_plugin_can_act_on(tmp_path: Path, plugins: list[PluginSettings]) -> None:
    Selections.heard.clear()
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=plugins,
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    shell.select(lambda: [(TextPart('not in the history'), 0, 3)])
    assert Selections.heard == []
    await shell.loader.close('exit')


class SharedSelections(Selections):
    scope = 'process'


async def test_a_process_scoped_plugin_lists_the_handled_sessions_blocks(tmp_path: Path) -> None:
    Selections.hosts.clear()
    store = SettingsStore(tmp_path / 'config.db')
    process = ProcessPlugins[None](store=store, builtin=(plugin(SharedSelections),))
    surface = PromptSurface(output=SurfaceTerminal(width=80, height=12), size=lambda: (80, 12))
    answer = TextPart('words')

    def session(
        output: IO[str], conversation: Transcript, blocks: Callable[[], Sequence[TranscriptBlock]] | None = None
    ) -> PluginLoader[None]:
        return PluginLoader[None](
            process=process,
            transcript_blocks=blocks,
            console=Console(file=output, force_terminal=True, width=80),
            conversation=conversation,
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
        )

    loading = session(io.StringIO(), Transcript())
    history: list[ModelResponse] = [ModelResponse(parts=[answer])]

    def blocks() -> list[TranscriptBlock]:
        return [TranscriptBlock(response=history[0], part_index=0) for _ in surface.transcript.parts()]

    shown = session(surface, Transcript(messages=history), blocks)
    await loading.load_all()
    await shown.load_all()
    [host] = Selections.hosts
    block = surface.markdown(render=source_render, width=80)
    block.extend('words')
    block.part = answer

    assert host.transcript_blocks() == (), 'the loading session shows no transcript'
    with handling(shown.live_session):
        assert [listed.part for listed in host.transcript_blocks()] == [answer]
    await shown.close('exit')
    await loading.close('exit')


def test_a_word_wrapped_mid_word_counts_once_in_the_rows_above() -> None:
    assert flow_rows(['see lon', 'gword here', 'next'], [False, True, False]) == 'see longword here\nnext'
    assert flow_rows(['see ', 'word'], [False, True]) == 'see \nword'


class Slow(Plugin):
    started: ClassVar[anyio.Event]
    stopped: ClassVar[anyio.Event]

    async def on_transcript_selection(self, event: TranscriptSelection) -> None:
        self.started.set()
        try:
            await anyio.sleep_forever()
        finally:
            self.stopped.set()


async def test_closing_the_session_ends_a_running_selection_handler(tmp_path: Path) -> None:
    Slow.started, Slow.stopped = anyio.Event(), anyio.Event()
    answer = TextPart('words')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin(Slow)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    shell.session.replace_messages([ModelResponse(parts=[answer])])
    shell.select(lambda: [(answer, 0, 3)])
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await Slow.started.wait()
        await shell.close('exit')
    assert Slow.stopped.is_set()


async def test_select_reads_the_spans_only_when_a_plugin_handles_the_selection(tmp_path: Path) -> None:
    Selections.heard.clear()
    Selections.selected = anyio.Event()
    asked: list[str] = []

    def spans() -> list[tuple[TextPart, int, int]]:
        asked.append('asked')
        return []

    Selections.hosts.clear()
    for plugins in ([], [plugin(Selections)]):
        shell = create_shell(
            Agent(TestModel()),
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=None,
            store=SettingsStore(tmp_path / f'config{len(plugins)}.db'),
            builtin_plugins=plugins,
            project=ProjectSettings(),
            headless=True,
        )
        await shell.loader.load_all()
        assert all(host.transcript_blocks() == () for host in Selections.hosts), 'a headless shell shows no transcript'
        shell.select(spans)
        await shell.loader.close('exit')
        assert asked == (['asked'] if plugins else [])


class Once(Plugin):
    started: ClassVar[anyio.Event]
    heard: ClassVar[list[str]] = []

    async def on_transcript_selection(self, event: TranscriptSelection) -> None:
        self.heard.append(event.text)
        self.started.set()
        try:
            await anyio.sleep_forever()
        except asyncio.CancelledError:
            pass  # A handler that swallows the one cancel: the queued event after it must not run.


async def test_closing_the_session_refuses_new_selections_and_stops_queued_ones(tmp_path: Path) -> None:
    Once.started, Once.heard = anyio.Event(), []
    first, second = TextPart('one'), TextPart('two')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin(Once)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    shell.session.replace_messages([ModelResponse(parts=[first]), ModelResponse(parts=[second])])
    shell.select(lambda: [(first, 0, 3), (second, 0, 3)])
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await Once.started.wait()
        await shell.close('exit')
    shell.select(lambda: [(second, 0, 3)])
    assert Once.heard == ['one'], 'the queued second event never ran, and the one after close was refused'


async def test_a_session_rejoined_after_a_failed_reload_takes_selections_again(tmp_path: Path) -> None:
    Selections.heard.clear()
    Selections.selected = anyio.Event()
    answer = TextPart('words')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin(Selections)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    shell.session.replace_messages([ModelResponse(parts=[answer])])
    await shell.close('exit')
    shell.join()
    await shell.loader.load_all()
    shell.select(lambda: [(answer, 0, 3)])
    await anyio.wait_all_tasks_blocked()
    assert [event.text for event in Selections.heard] == ['wor']
    await shell.close('exit')


class Stubborn(Plugin):
    cancelled: ClassVar[asyncio.Event]
    release: ClassVar[asyncio.Event]
    ended: ClassVar[list[str]] = []

    async def on_transcript_selection(self, event: TranscriptSelection) -> None:
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            await self.release.wait()  # swallows the cancel, so the drain waits here

    async def on_session_end(self, event: SessionEnd) -> None:
        self.ended.append(event.reason)


async def test_a_cancelled_close_still_ends_the_plugins(tmp_path: Path) -> None:
    Stubborn.cancelled, Stubborn.release, Stubborn.ended = asyncio.Event(), asyncio.Event(), []
    answer = TextPart('words')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin(Stubborn)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    shell.session.replace_messages([ModelResponse(parts=[answer])])
    shell.select(lambda: [(answer, 0, 3)])
    closing = asyncio.create_task(shell.close('exit'))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await Stubborn.cancelled.wait()
        closing.cancel()
        Stubborn.release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
    assert Stubborn.ended == ['exit']


async def test_a_part_the_running_turn_finished_receiving_is_reported(tmp_path: Path) -> None:
    Selections.hosts.clear()
    Selections.heard.clear()
    Selections.selected = anyio.Event()
    terminal = SurfaceTerminal(width=80, height=12)
    surface = PromptSurface(output=terminal, size=lambda: (80, 12))
    heard_listing: list[list[TranscriptBlock]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) > 1:
            yield 'Done.'
            return
        yield 'First I will check the config.'
        yield {0: DeltaToolCall(name='look', json_args='{}', tool_call_id='c1')}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool
    async def look(ctx: RunContext[object]) -> str:
        [response] = [m for m in ctx.messages if isinstance(m, ModelResponse)]
        part = response.parts[0]
        assert isinstance(part, TextPart)
        block = surface.markdown(render=source_render, width=80)
        block.extend(part.content)
        block.part = part
        heard_listing.append(list(Selections.hosts[0].transcript_blocks()))
        shell.select(lambda: [(part, 0, 5)])
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await Selections.selected.wait()
        return 'ok'

    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=surface, force_terminal=True, width=80),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin(Selections)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await shell.session.prompt('look around')
    [selection] = Selections.heard
    assert selection.text == 'First'
    assert [[listed.part.content for listed in listing] for listing in heard_listing] == [
        ['First I will check the config.']
    ]
    await shell.loader.close('exit')


async def test_a_selection_over_several_answers_reaches_the_plugin_in_order(tmp_path: Path) -> None:
    Selections.heard.clear()
    Selections.selected, Selections.expected = anyio.Event(), 2
    first, second = TextPart('one'), TextPart('two')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin(Selections)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    shell.session.replace_messages([ModelResponse(parts=[first]), ModelResponse(parts=[second])])
    shell.select(lambda: [(first, 0, 3), (second, 0, 3)])
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await Selections.selected.wait()
    Selections.expected = 1
    assert [event.text for event in Selections.heard] == ['one', 'two']
    await shell.loader.close('exit')


class Holding(Plugin):
    started: ClassVar[anyio.Event]
    release: ClassVar[anyio.Event]
    finished: ClassVar[anyio.Event]
    ended: ClassVar[list[str]] = []

    async def on_transcript_selection(self, event: TranscriptSelection) -> None:
        self.started.set()
        await self.release.wait()
        self.ended.append('handler done')

    async def on_session_end(self, event: SessionEnd) -> None:
        self.ended.append('session end')
        self.finished.set()


class SharedHolding(Holding):
    scope = 'process'


@pytest.mark.parametrize('holding', [Holding, SharedHolding])
async def test_unloading_a_plugin_waits_for_its_running_selection_handler(
    tmp_path: Path, holding: type[Holding]
) -> None:
    Holding.started, Holding.release, Holding.finished = anyio.Event(), anyio.Event(), anyio.Event()
    Holding.ended.clear()
    answer = TextPart('words')
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin(holding)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    shell.session.replace_messages([ModelResponse(parts=[answer])])
    shell.select(lambda: [(answer, 0, 3)])
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await Holding.started.wait()
        await shell.loader.unload(holding.__name__.lower())
        assert Holding.ended == [], 'the plugin does not end while its handler runs'
        Holding.release.set()
        await Holding.finished.wait()
    assert Holding.ended == ['handler done', 'session end']
    await shell.close('exit')


async def test_a_plugin_ends_once_the_last_hold_is_released(tmp_path: Path) -> None:
    Holding.finished = anyio.Event()
    Holding.ended.clear()
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[plugin(Holding)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    async with shell.loader.hold():
        async with shell.loader.hold():
            await shell.loader.unload('holding')
        assert Holding.ended == [], 'one hold is still open'
    assert Holding.ended == ['session end']
    await shell.close('exit')


async def test_a_painted_drag_across_two_answers_reaches_the_plugin_for_each(tmp_path: Path) -> None:
    Selections.hosts.clear()
    Selections.heard.clear()
    Selections.selected, Selections.expected = anyio.Event(), 2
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
        builtin_plugins=[plugin(Selections)],
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    first, second = TextPart('Alpha beta gamma beta.'), TextPart('Delta beta epsilon.')
    shell.session.replace_messages([ModelResponse(parts=[first]), ModelResponse(parts=[second])])
    for part in (first, second):
        block = surface.markdown(render=source_render, width=80)
        block.write(source_render(source=part.content, width=80))
        block.extend(part.content)
        block.part = part
    surface.paint(('> ',))

    lines = terminal.lines()
    top = next(index for index, line in enumerate(lines) if 'Alpha' in line)
    bottom = next(index for index, line in enumerate(lines) if 'Delta' in line)
    start = lines[top].index('gamma') + 1
    end = lines[bottom].index('beta') + 2
    surface.transcript_key('mouse', press(start, top + 1))
    surface.transcript_key('mouse', drag(end, bottom + 1))
    assert surface.transcript_key('mouse', release(end, bottom + 1))
    shell.select(surface.selected_spans)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await Selections.selected.wait()
    Selections.expected = 1
    assert [event.text for event in Selections.heard] == ['gamma beta', 'Delta beta']
    await shell.loader.close('exit')


async def test_a_drag_in_a_real_terminal_reaches_the_plugin(tmp_path: Path) -> None:
    """From the terminal's own editor, through the `Terminal` wiring and the session, to the plugin's handler."""
    Selections.hosts.clear()
    Selections.heard.clear()
    Selections.selected, Selections.expected = anyio.Event(), 1
    desk = Desk(tmp_path, builtin=(plugin(Selections),))

    async def body() -> None:
        await settle(lambda: desk.terminal.editor is not None and bool(Selections.hosts))
        editor = desk.terminal.editor
        assert editor is not None
        surface = editor.output
        surface.full_screen = True
        answer = TextPart('Run the migration behind a flag.')
        desk.home.session.replace_messages([ModelResponse(parts=[answer])])
        block = surface.markdown(render=source_render, width=100)
        block.write(source_render(source=answer.content, width=100))
        block.extend(answer.content)
        block.part = answer
        editor.paint()
        lines = desk.screen.lines()
        row = next(index for index, line in enumerate(lines) if 'migration' in line)
        start, end = lines[row].index('migration') + 1, lines[row].index('behind') + 3
        editor.feed('mouse', press(start, row + 1))
        editor.feed('mouse', drag(end, row + 1))
        editor.feed('mouse', release(end, row + 1))
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await Selections.selected.wait()
        desk.home.send_input('/exit')

    assert await desk.run(body) == 'exit'
    [selection] = Selections.heard
    assert (selection.text, selection.block.part_index) == ('migration behind', 0)

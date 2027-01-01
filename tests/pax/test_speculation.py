"""Speculative execution without the sandbox: the switch, the row, sandbox call display, and the chord.

These run without `pydantic-monty`; `test_speculative_mode.py` covers the sandbox wiring.
"""

import importlib.metadata
import io
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from pydantic_ai import PartStartEvent
from pydantic_ai.messages import AgentStreamEvent, FunctionToolCallEvent, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai_pax import StreamRenderer
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import Settings, resolve_settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.eager_timing import EAGER_TIMING_EVENTS, EagerExecutionCompletedEvent
from pydantic_ai_pax.runtime.sandbox_calls import (
    SHOW_SANDBOX_CALLS_EVENTS,
    DelegationCallStartedEvent,
    SandboxCallFinishedEvent,
    SandboxCallOrder,
    SandboxCallStartedEvent,
)
from pydantic_ai_pax.runtime.speculation import Speculation, SpeculationCounters
from pydantic_ai_pax.ui.prompt.image_input import ImageInput
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from pydantic_ai_pax.ui.rendering import theme


def plain(row: str) -> str:
    return Text.from_ansi(row).plain


def speculation(tmp_path: Path, console: Console | None = None) -> Speculation:
    store = SettingsStore(tmp_path / 'config.db')
    context = CommandContext(
        settings=store.load(),
        store=store,
        apply_setting=lambda key, settings: None,
    )
    return Speculation(context=context, console=console or Console(file=io.StringIO()))


class TestDefaults:
    @pytest.fixture
    def native_tools(self) -> None:
        """The shipped defaults, not the suite's code-mode-off stand-in."""

    def test_code_mode_on_and_speculation_off(self) -> None:
        assert (Settings().code_mode, Settings().speculative_code_mode) == (True, False)
        # Older settings never saved `run.code_mode`, so they get it; a saved speculation choice stands.
        assert resolve_settings({'run.speculative_code_mode': True}).code_mode is True
        assert resolve_settings({'run.code_mode': False}).code_mode is False


class TestSwitch:
    def test_off_by_default_and_older_settings_load(self) -> None:
        assert Settings().speculative_code_mode is False
        assert resolve_settings({'display.thinking': False}).speculative_code_mode is False
        assert resolve_settings({'run.speculative_code_mode': True}).speculative_code_mode is True

    def test_toggle_persists_and_shows_row_only_while_on(self, tmp_path: Path) -> None:
        switch = speculation(tmp_path)
        assert switch.row() == ''
        assert switch.capabilities([]) == []

        assert switch.toggle() == 'Speculative execution on. Ctrl+X Ctrl+S toggles it.'
        assert SettingsStore(tmp_path / 'config.db').overrides() == {'run.speculative_code_mode': True}
        assert plain(switch.row()).startswith('Speculative Execution  0 hits')

        switch.counters.hits = 2
        assert switch.toggle().startswith('Speculative execution off')
        assert switch.row() == ''
        assert switch.capabilities([]) == []
        switch.toggle()
        assert plain(switch.row()).startswith('Speculative Execution  2 hits')

    @pytest.mark.parametrize('bound', [False, True])
    def test_toggle_during_a_turn_keeps_its_row_and_marks_the_next_prompt(self, tmp_path: Path, bound: bool) -> None:
        switch = speculation(tmp_path)
        if bound:
            switch.toggle()
        with switch.turn():
            assert switch.toggle().endswith('from the next prompt; this turn keeps its tools.')
            # The row stays while either the running turn or the next prompt speculates.
            pending = 'off' if bound else 'on'
            assert plain(switch.row()) == f'{plain(switch.counters.row())}    {pending} from the next prompt'
            assert switch.toggle() == f'Speculative execution {"on" if bound else "off"}. Ctrl+X Ctrl+S toggles it.'
            assert (switch.row() != '') is bound
            switch.toggle()
        assert (switch.row() == '') is bound
        assert 'next prompt' not in plain(switch.row())

    def test_missing_sandbox_dependency_warns_and_runs_natively(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = io.StringIO()
        switch = speculation(tmp_path, Console(file=output, width=200))
        switch.toggle()
        monkeypatch.setitem(sys.modules, 'pydantic_ai_pax.runtime.speculative_mode', None)
        assert switch.capabilities([]) == []
        assert 'Code mode is unavailable' in output.getvalue()

    def test_sandbox_dependency_ships_with_clai(self) -> None:
        """A plain `pydantic-ai-pax` install must bring Monty, not leave it behind a harness extra."""
        requires = importlib.metadata.metadata('pydantic-ai-pax').get_all('Requires-Dist') or []
        monty = [req for req in requires if req.startswith('pydantic-monty')]
        assert monty, 'pydantic-monty must be a pydantic-ai-pax dependency'
        assert all('extra ==' not in req for req in monty)


class TestRow:
    def test_matches_code_puppy_layout(self) -> None:
        counters = SpeculationCounters(hits=29, misses=1, wasted=0, speculative_ms=520, eager_ms=6_549)
        assert plain(counters.row()) == (
            'Speculative Execution  29 hits \u00b7 1 miss \u00b7 0 wasted    saved \u2265 7.0s'
        )

    def test_counts_light_up_only_when_nonzero(self) -> None:
        idle = SpeculationCounters().row()
        assert theme.sgr(theme.SUCCESS, bold=True) not in idle
        busy = SpeculationCounters(hits=1, wasted=1, eager_ms=100).row()
        assert f'{theme.sgr(theme.SUCCESS, bold=True)}1 hit' in busy
        assert f'{theme.sgr(theme.ERROR, bold=True)}1 wasted' in busy
        assert f'{theme.sgr(theme.MUTED)}0 misses' in busy
        assert f'{theme.sgr(theme.SUCCESS, bold=True)}saved \u2265 0.1s' in busy


class TestSandboxCallOrder:
    async def test_plugin_renderers_see_sandbox_calls(self) -> None:
        seen: list[str] = []

        def plugin(event: AgentStreamEvent) -> str | None:
            if isinstance(event, FunctionToolCallEvent):
                seen.append(event.part.tool_name)
                return 'drawn by plugin'
            return None  # pragma: lax no cover

        output = io.StringIO()
        renderer = StreamRenderer(Console(file=output), stop_loading=lambda: None, renderers=[plugin])
        code = ToolCallPart(tool_name='run_code', args={'code': 'await read_file(path="a.py")'}, tool_call_id='parent')
        await renderer.on_stream_event(FunctionToolCallEvent(code))
        call = ToolCallPart(tool_name='read_file', args={'path': 'a.py'}, tool_call_id='parent__1')
        await renderer.on_stream_event(SandboxCallStartedEvent(tool_call_id='parent__1', call=call))
        assert seen == ['run_code', 'read_file']
        assert output.getvalue().count('drawn by plugin') == 2

    async def test_inner_calls_shown_first_leave_no_argless_run_code_header(self) -> None:
        output = io.StringIO()
        renderer = StreamRenderer(Console(file=output, width=80), stop_loading=lambda: None)
        call = ToolCallPart(tool_name='read_file', args={'path': 'a.py'}, tool_call_id='eager__1')
        await renderer.on_stream_event(SandboxCallStartedEvent(call=call))
        code = ToolCallPart(tool_name='run_code', args={'code': 'await read_file(path="a.py")'}, tool_call_id='eager')
        await renderer.on_stream_event(FunctionToolCallEvent(code))
        await renderer.finish()
        assert output.getvalue() == '● read_file a.py\n\n'

    async def test_run_code_without_inner_calls_shows_its_code(self) -> None:
        output = io.StringIO()
        renderer = StreamRenderer(Console(file=output, width=80), stop_loading=lambda: None)
        code = ToolCallPart(tool_name='run_code', args={'code': 'print(1)'}, tool_call_id='plain')
        await renderer.on_stream_event(FunctionToolCallEvent(code))
        await renderer.finish()
        assert output.getvalue() == '● run_code code="print(1)"\n\n'

    def test_each_run_code_header_renders_once(self) -> None:
        order = SandboxCallOrder()
        call = ToolCallPart(tool_name='read_file', tool_call_id='eager__1')
        assert order.tool_events(SandboxCallStartedEvent(call=call)) == [FunctionToolCallEvent(call)]
        assert order.tool_events(SandboxCallStartedEvent(call=call)) == [FunctionToolCallEvent(call)]
        late = FunctionToolCallEvent(ToolCallPart(tool_name='run_code', tool_call_id='eager'))
        assert order.tool_events(late) == []

        after_stream = FunctionToolCallEvent(ToolCallPart(tool_name='run_code', tool_call_id='parent'))
        assert order.tool_events(after_stream) is None
        call = ToolCallPart(tool_name='read_file', tool_call_id='parent__1')
        assert order.tool_events(SandboxCallStartedEvent(call=call)) == [FunctionToolCallEvent(call)]
        direct = FunctionToolCallEvent(ToolCallPart(tool_name='read_file', tool_call_id='direct'))
        assert order.tool_events(direct) is None
        assert order.tool_events(direct) is None
        assert order.tool_events(SandboxCallStartedEvent(call=replace(call, tool_call_id='parent__2'))) == [
            FunctionToolCallEvent(replace(call, tool_call_id='parent__2'))
        ]
        assert order.tool_events(PartStartEvent(index=0, part=TextPart('hi'))) is None


@contextmanager
def live_prompt(
    *, height: int, pinned: Callable[[], str], chords: Mapping[str, Callable[[], str]] | None = None
) -> Generator[LivePrompt]:
    console = Console(file=io.StringIO(), force_terminal=True, width=100, height=height)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        yield LivePrompt(
            console=console,
            commands=Commands(),
            history=InMemoryHistory(),
            images=ImageInput(),
            interrupts=Interrupts(),
            toolbar=lambda: [('', 'ready')],
            clock=lambda: 0,
            chords=chords,
            pinned=pinned,
        )


class TestChord:
    def test_ctrl_x_ctrl_s_toggles_and_pins_the_row(self) -> None:
        toggles: list[str] = []

        def toggle() -> str:
            toggles.append('toggled')
            return 'Speculative execution on'

        with live_prompt(height=24, pinned=lambda: 'PINNED ROW', chords={'ctrl-x ctrl-s': toggle}) as live:
            live.feed('ctrl-x')
            live.feed('ctrl-s')
            frame = [plain(row) for row in live.frame()]
            assert toggles == ['toggled']
            assert frame[-2:] == ['PINNED ROW', 'Speculative execution on']

            live.feed('ctrl-x')
            live.feed('a')
            assert toggles == ['toggled']
            assert live.buffer.text == 'a'
            assert plain(live.frame()[-1]).startswith('ready')

    def test_a_chord_prefix_can_act_on_its_own_and_again_after_another_key(self) -> None:
        """Ctrl+X acts, and completes its own chord only when pressed twice in a row.

        Not a VCR test: `LivePrompt` key handling, with no model request.
        """
        chords = {'ctrl-x': lambda: 'offered', 'ctrl-x ctrl-x': lambda: 'confirmed', 'ctrl-b': lambda: 'moved'}
        with live_prompt(height=24, pinned=lambda: '', chords=chords) as live:
            seen: list[str] = []
            for key in ('ctrl-x', 'ctrl-x', 'ctrl-x', 'ctrl-b', 'ctrl-x'):
                live.feed(key)
                seen.append(live.notice)
            assert seen == ['offered', 'confirmed', 'offered', 'moved', 'offered']
            live.feed('a')
            assert (live.notice, live.buffer.text) == ('', 'a')

    def test_a_single_key_chord_acts_at_once_and_keeps_the_draft(self) -> None:
        presses: list[str] = []

        def promote() -> str:
            presses.append('ctrl-b')
            return '1 task(s) moved to background. /tasks to inspect.'

        with live_prompt(height=24, pinned=lambda: 'PINNED ROW', chords={'ctrl-b': promote}) as live:
            live.feed('a')
            live.feed('ctrl-b')
            assert presses == ['ctrl-b']
            assert live.buffer.text == 'a'
            assert plain(live.frame()[-1]) == '1 task(s) moved to background. /tasks to inspect.'

    @pytest.mark.parametrize(('height', 'shown'), [(6, False), (7, True)])
    def test_pinned_row_only_takes_a_spare_row(self, height: int, shown: bool) -> None:
        with live_prompt(height=height, pinned=lambda: 'PINNED ROW') as live:
            frame = [plain(row) for row in live.frame()]
        # `PromptSurface.paint` keeps the last `height - 2` rows; the title rule must survive.
        assert len(frame) <= height - 2
        assert frame[0].startswith('\u2500')
        assert ('PINNED ROW' in frame) is shown


def test_clai2_capability_events_are_namespaced_by_the_capability_that_emits_them() -> None:
    call = ToolCallPart('shell', tool_call_id='run__1')
    result = ToolReturnPart('shell', 'ok', tool_call_id='run__1')
    assert (SHOW_SANDBOX_CALLS_EVENTS, EAGER_TIMING_EVENTS) == ('show_sandbox_calls', 'eager_timing')
    assert [
        SandboxCallStartedEvent(call=call).kind,
        DelegationCallStartedEvent(call=call).kind,
        SandboxCallFinishedEvent(result=result).kind,
        EagerExecutionCompletedEvent(saved_ms=1.0).kind,
    ] == [
        'show_sandbox_calls.sandbox_call_started',
        'show_sandbox_calls.delegation_call_started',
        'show_sandbox_calls.sandbox_call_finished',
        'eager_timing.eager_execution_completed',
    ]

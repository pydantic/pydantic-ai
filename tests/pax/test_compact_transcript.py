"""Compact transcript mode (`display.transcript = compact`): bounded turn process and Ctrl+O expansion."""

import gc
import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console, RenderableType
from rich.text import Text

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    CapabilityEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryInfo,
    ToolCallPart,
    ToolRetryCause,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.file_system import FileChangeRequestedEvent, FileEditedEvent, FileWrittenEvent
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import StreamRenderer, chat
from pydantic_ai_pax.commands import set_completions
from pydantic_ai_pax.config import Settings, resolve_settings
from pydantic_ai_pax.config.project_settings import SAFE_PROJECT_KEYS, widens
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.sandbox_calls import (
    DelegationCallStartedEvent,
    DelegationToolCallEvent,
    SandboxCallFinishedEvent,
    SandboxCallStartedEvent,
)
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.ui.menus.field_menu import CUSTOM, FieldMenu
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource
from pydantic_ai_pax.ui.menus.transcript_preview import transcript_preview
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptBuffer
from pydantic_ai_pax.ui.rendering import compact_renderer, theme
from pydantic_ai_pax.ui.rendering.compact_renderer import CompactStreamRenderer
from pydantic_ai_pax.ui.rendering.compact_transcript import CompactTranscript
from pydantic_ai_pax.ui.rendering.history import render_history
from pydantic_ai_pax.ui.rendering.native_tool_calls import NativeToolResultEvent
from pydantic_ai_pax.ui.rendering.rendering import print_prompt, render_markdown
from pydantic_ai_pax.ui.rendering.tool_output import ColorSystemName
from tests.pax.menu_script import make_context


@dataclass(kw_only=True)
class _UnrelatedEvent(CapabilityEvent, namespace='test', name='compact_unrelated'):
    pass


def _call(name: str, call_id: str, **args: object) -> FunctionToolCallEvent:
    return FunctionToolCallEvent(part=ToolCallPart(name, args, tool_call_id=call_id))


def _result(
    name: str,
    call_id: str,
    content: str = 'ok',
    *,
    outcome: str = 'success',
    retry: RetryInfo[ToolRetryCause] | None = None,
) -> FunctionToolResultEvent:
    return FunctionToolResultEvent(
        part=ToolReturnPart(
            name,
            content,
            tool_call_id=call_id,
            outcome='failed' if outcome == 'failed' else 'retried' if outcome == 'retried' else 'success',
            retry=retry,
        )
    )


def _live(
    *,
    width: int = 100,
    show_thinking: bool = True,
    smooth: bool = False,
    tool_calls: str = 'detailed',
    show_tool_output: bool = False,
    shell_lines: int = 20,
    renderers: Sequence[Callable[[AgentStreamEvent], RenderableType | None]] = (),
    clock_values: list[float] | None = None,
) -> tuple[PromptSurface, CompactStreamRenderer]:
    surface = PromptSurface(output=io.StringIO(), size=lambda: (width, 30))
    console = Console(file=surface, force_terminal=True, color_system='truecolor', width=width)
    ticks = iter(clock_values) if clock_values is not None else None
    renderer = CompactStreamRenderer(
        console,
        stop_loading=lambda: None,
        show_thinking=show_thinking,
        show_tool_output=show_tool_output,
        shell_lines=shell_lines,
        tool_calls='grouped' if tool_calls == 'grouped' else 'detailed',
        renderers=renderers,
        smooth=smooth,
        clock=(lambda: next(ticks)) if ticks is not None else (lambda: 0.0),
    )
    return surface, renderer


def _rows(surface: PromptSurface, *, width: int = 100) -> list[str]:
    lines = [Text.from_ansi(row).plain for row in surface.transcript.frame(width=width, height=200).rows]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def test_setting_validation_completion_and_safe_project_key() -> None:
    assert Settings().transcript == 'full'
    assert resolve_settings({'display.transcript': 'compact'}).transcript == 'compact'
    assert resolve_settings({'display.transcript': 'full'}).transcript == 'full'
    with pytest.raises(ValueError):
        resolve_settings({'display.transcript': 'minimal'})
    assert tuple(set_completions(['display.transcript', ''])) == ('full', 'compact')
    assert 'display.transcript' in SAFE_PROJECT_KEYS
    assert not widens('display.transcript', 'compact', saved=Settings())


def test_set_menu_previews_transcript_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    full = Text.from_ansi(transcript_preview('full', width=70)).plain
    compact = Text.from_ansi(transcript_preview('compact', width=70)).plain
    assert 'Thinking Checking the test failure' in full
    assert '● edit_file src/app.py' in full
    assert '- old' in full and '+ new' in full
    assert '○ Thought for 4s (Checking the test failure in app.py.)' in compact
    assert '● Explored 2 files (app.py, util.py)' in compact
    assert '● Edited 1 file (app.py)' in compact
    assert '● Ran 2 commands (pytest -q, ruff check)' in compact
    assert '- old' not in compact
    assert 'Fixed the check and tests pass.' in compact

    context, _ = make_context(tmp_path)
    menu = FieldMenu(SettingsSource(context))
    row = menu.row_for('display.transcript')
    assert row is not None and row.choices == ('full', 'compact')
    output = io.StringIO()
    monkeypatch.setattr('sys.stdout', output)
    monkeypatch.setenv('COLUMNS', '100')
    monkeypatch.setenv('LINES', '30')
    keys = iter(['down', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.field_menu.menu_key', lambda: next(keys))
    result = menu.build_choices(row).run()
    assert result.item is not None and result.item.value == 'compact'
    plain = Text.from_ansi(output.getvalue().replace('\r\n', '\n')).plain
    assert '● Explored 2 files (app.py, util.py)' in plain
    keys = iter(['down', 'down', 'enter'])
    result = menu.build_choices(row).run()
    assert result.item is not None and result.item.value == CUSTOM


async def test_consecutive_same_kind_actions_collapse_with_previews_and_status_dots() -> None:
    surface, renderer = _live(width=100)
    await renderer.on_stream_event(_call('read_file', 'r1', path='docs/herdr.md'))
    await renderer.on_stream_event(_call('file_info', 'r2', path='docs/agent-messaging.md'))
    await renderer.on_stream_event(_call('list_files', 'r3', path='src/pax', glob='*.py'))
    await renderer.on_stream_event(_call('grep', 'r4', pattern='StreamRenderer', path='src'))
    await renderer.on_stream_event(_call('search_files', 'r5', pattern='*.md'))
    await renderer.on_stream_event(_call('read_file', 'r6', file='bad-arg'))
    # While pending, the dot is muted.
    pending_ansi = surface.transcript.frame(width=100, height=20).rows[0]
    console = Console(force_terminal=True, color_system='truecolor')
    assert Text.from_ansi(pending_ansi).get_style_at_offset(console, 0).color == console.get_style(theme.MUTED).color

    for call_id, name in (
        ('r1', 'read_file'),
        ('r2', 'file_info'),
        ('r3', 'list_files'),
        ('r4', 'grep'),
        ('r5', 'search_files'),
        ('r6', 'read_file'),
    ):
        await renderer.on_stream_event(_result(name, call_id))

    # Once all calls in the group succeed, the dot turns SUCCESS.
    done_ansi = surface.transcript.frame(width=100, height=20).rows[0]
    assert Text.from_ansi(done_ansi).get_style_at_offset(console, 0).color == console.get_style(theme.SUCCESS).color

    # Native MCP tool call + failure turns the dot ERROR.
    mcp_call = NativeToolCallPart(
        tool_name='mcp_server:chrome-devtools',
        args={'action': 'call_tool', 'tool_name': 'list_pages', 'tool_args': {}},
        tool_call_id='m1',
        provider_name='anthropic',
    )
    await renderer.on_stream_event(PartEndEvent(index=1, part=mcp_call))
    mcp_return = NativeToolReturnPart(
        tool_name='mcp_server:chrome-devtools',
        content={'is_error': True, 'content': [{'text': 'browser closed'}]},
        tool_call_id='m1',
        provider_name='anthropic',
    )
    await renderer.on_stream_event(PartStartEvent(index=2, part=mcp_return))
    # Second provider-native MCP tool call also groups into `Called 2 MCP tools`.
    mcp_call2 = NativeToolCallPart(
        tool_name='mcp_server:github',
        args={'action': 'call_tool', 'tool_name': 'list_prs', 'tool_args': {'repo': 'pydantic/pydantic-ai'}},
        tool_call_id='m2',
        provider_name='anthropic',
    )
    await renderer.on_stream_event(PartEndEvent(index=3, part=mcp_call2))
    mcp_return2 = NativeToolReturnPart(
        tool_name='mcp_server:github',
        content={'content': [{'text': 'ok'}]},
        tool_call_id='m2',
        provider_name='anthropic',
    )
    await renderer.on_stream_event(PartStartEvent(index=4, part=mcp_return2))
    # Ordinary function tool stays in `tool` group.
    await renderer.on_stream_event(_call('lookup_ticket', 't1', ticket='123'))
    await renderer.on_stream_event(_result('lookup_ticket', 't1'))
    await renderer.finish()

    rendered = _rows(surface, width=100)
    assert (
        rendered[0]
        == "● Explored 3 files, 1 listing, 2 searches (+2 · pax *.py, 'StreamRenderer', '*.md', file=\"bad-arg\")"
    )
    assert rendered[1] == '● Called 2 MCP tools · 1 failed (chrome-devtools/list_pages, github/list_prs)'
    assert rendered[2] == '● Called 1 tool (lookup_ticket) · ctrl+o to expand'
    mcp_row_ansi = surface.transcript.frame(width=100, height=20).rows[1]
    assert Text.from_ansi(mcp_row_ansi).get_style_at_offset(console, 0).color == console.get_style(theme.ERROR).color


async def test_run_code_wrapper_noise_is_hidden_in_both_arrival_orders() -> None:
    surface, renderer = _live(width=100)
    # Order A: slow stream where `run_code` arrives BEFORE its nested sandbox calls;
    # once the nested sandbox call arrives, the wrapper entry disappears.
    await renderer.on_stream_event(_call('run_code', 'rc1', code='print(await shell(command="git status"))'))
    assert _rows(surface) == ['● Called 1 tool (run_code) · ctrl+o to expand']
    await renderer.on_stream_event(
        SandboxCallStartedEvent(call=ToolCallPart('shell', {'command': 'git status'}, tool_call_id='rc1__0'))
    )
    await renderer.on_stream_event(CommandStartedEvent(tool_call_id='rc1__0', command='git status', pid=1))
    await renderer.on_stream_event(
        SandboxCallFinishedEvent(result=ToolReturnPart('shell', 'clean', tool_call_id='rc1__0'))
    )
    await renderer.on_stream_event(_result('run_code', 'rc1'))

    # Order B: eager execution where nested sandbox call arrives BEFORE `run_code`.
    await renderer.on_stream_event(
        SandboxCallStartedEvent(call=ToolCallPart('read_file', {'path': 'src/app.py'}, tool_call_id='rc2__0'))
    )
    await renderer.on_stream_event(
        SandboxCallFinishedEvent(result=ToolReturnPart('read_file', 'ok', tool_call_id='rc2__0'))
    )
    await renderer.on_stream_event(_call('run_code', 'rc2', code='print(await read_file(path="src/app.py"))'))
    await renderer.on_stream_event(_result('run_code', 'rc2'))

    # Pure Python `run_code` with no nested calls surfaces as a generic tool call.
    await renderer.on_stream_event(_call('run_code', 'rc3', code='total = 2 + 2\nprint(total)'))
    await renderer.on_stream_event(_result('run_code', 'rc3', '4'))

    # Wrapper `run_code` that fails in Python after a successful inner call surfaces the error.
    await renderer.on_stream_event(
        SandboxCallStartedEvent(call=ToolCallPart('read_file', {'path': 'a.py'}, tool_call_id='rc4__0'))
    )
    await renderer.on_stream_event(
        SandboxCallFinishedEvent(result=ToolReturnPart('read_file', 'ok', tool_call_id='rc4__0'))
    )
    await renderer.on_stream_event(_result('run_code', 'rc4', 'NameError: x', outcome='failed'))

    # Wrapper `run_code` whose inner call already failed does not duplicate the failure.
    await renderer.on_stream_event(
        SandboxCallStartedEvent(call=ToolCallPart('read_file', {'path': 'missing.py'}, tool_call_id='rc5__0'))
    )
    await renderer.on_stream_event(
        SandboxCallFinishedEvent(
            result=ToolReturnPart('read_file', 'not found', tool_call_id='rc5__0', outcome='failed')
        )
    )
    await renderer.on_stream_event(_result('run_code', 'rc5', 'not found', outcome='failed'))
    await renderer.finish()

    assert _rows(surface, width=100) == [
        '● Ran 1 command (git status)',
        '● Explored 1 file (app.py)',
        '● Called 1 tool (run_code)',
        '● Explored 1 file (a.py)',
        '● Called 1 tool · 1 failed (run_code)',
        '● Explored 1 file · 1 failed (missing.py) · ctrl+o to expand',
    ]

    # Custom user tools named `shell` or `edit_file` without capability events stay generic tools.
    custom_surface, custom_renderer = _live(width=100)
    await custom_renderer.on_stream_event(_call('shell', 'u1', command='not-harness'))
    await custom_renderer.on_stream_event(_result('shell', 'u1'))
    await custom_renderer.on_stream_event(_call('edit_file', 'u2', path='not-harness.py'))
    await custom_renderer.on_stream_event(_result('edit_file', 'u2'))
    await custom_renderer.finish()
    assert _rows(custom_surface, width=100) == ['● Called 2 tools (shell, edit_file) · ctrl+o to expand']

    # Removing the sole wrapper entry when only a delegation runs inside `run_code` leaves the block empty cleanly.
    del_surface, del_renderer = _live(width=100)
    await del_renderer.on_stream_event(_call('run_code', 'rc-del', code='await delegate()'))
    await del_renderer.on_stream_event(
        DelegationCallStartedEvent(call=ToolCallPart('delegate', {}, tool_call_id='rc-del__0'))
    )
    assert _rows(del_surface, width=100) == []
    await del_renderer.on_stream_event(_result('run_code', 'rc-del'))
    await del_renderer.finish()
    assert _rows(del_surface, width=100) == []

    # Same sole-wrapper removal on non-TTY never creates a stray block or prints blank lines.
    del_out = io.StringIO()
    del_non_tty = CompactStreamRenderer(
        Console(file=del_out, width=100, color_system=None),
        stop_loading=lambda: None,
        smooth=False,
    )
    await del_non_tty.on_stream_event(_call('run_code', 'rc-del-nt', code='await delegate()'))
    await del_non_tty.on_stream_event(
        DelegationCallStartedEvent(call=ToolCallPart('delegate', {}, tool_call_id='rc-del-nt__0'))
    )
    await del_non_tty.on_stream_event(_result('run_code', 'rc-del-nt'))
    await del_non_tty.finish()
    assert del_out.getvalue() == ''


async def test_thinking_collapses_with_duration_or_without_and_respects_show_thinking() -> None:
    surface, renderer = _live(width=100, smooth=True, clock_values=[10.0, 163.0, 170.0, 170.0, 180.0, 180.2])
    await renderer.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('')))
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=None)))
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='   ')))
    assert _rows(surface) == []  # Empty/whitespace-only thinking stays hidden until text arrives.
    await renderer.on_stream_event(
        PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='**Path resolution**'))
    )
    assert _rows(surface) == ['○ Thinking… (Path resolution) · ctrl+o to expand']
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='\nmore details')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=ThinkingPart('**Path resolution**\nmore details')))
    # Empty signature-only thinking produces no row.
    empty = ThinkingPart('', signature='enc')
    await renderer.on_stream_event(PartStartEvent(index=1, part=empty))
    await renderer.on_stream_event(PartEndEvent(index=1, part=empty))
    # Prefix-only thinking renders without parenthesized preview.
    await renderer.on_stream_event(PartStartEvent(index=2, part=ThinkingPart('###')))
    await renderer.on_stream_event(PartEndEvent(index=2, part=ThinkingPart('###')))
    await renderer.finish()
    assert _rows(surface) == [
        '○ Thought for 2m 33s (Path resolution)',
        '○ Thought for <1s · ctrl+o to expand',
    ]

    # Non-timed replay (`smooth=False`) omits bogus `0s`.
    replay_surface, replay = _live(width=100, smooth=False)
    await replay.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('# Checking config\nbody')))
    await replay.on_stream_event(PartEndEvent(index=0, part=ThinkingPart('# Checking config\nbody')))
    await replay.finish()
    assert _rows(replay_surface) == ['○ Thought (Checking config) · ctrl+o to expand']

    # `show_thinking=False` hides thinking completely.
    hidden_surface, hidden = _live(width=100, show_thinking=False)
    await hidden.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('secret thought')))
    await hidden.on_stream_event(PartEndEvent(index=0, part=ThinkingPart('secret thought')))
    await hidden.on_stream_event(PartStartEvent(index=1, part=TextPart('Final answer.')))
    await hidden.on_stream_event(PartEndEvent(index=1, part=TextPart('Final answer.')))
    await hidden.finish()
    assert _rows(hidden_surface) == ['Final answer.']


async def test_intermediate_text_and_file_diffs_fold_into_process_and_ctrl_o_expands() -> None:
    surface, renderer = _live(width=100, tool_calls='grouped', show_tool_output=True)
    print_prompt(renderer.console, 'fix the bug')

    # Intermediate text emitted BEFORE tool calls (streamed via deltas).
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('')))
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='Let me check app.py.')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('Let me check app.py.')))
    assert renderer.rendered_text is True

    # Tool calls fold the intermediate text into the process block.
    await renderer.on_stream_event(_call('edit_file', 'e1', path='src/app.py'))
    assert renderer.rendered_text is False
    await renderer.on_stream_event(
        FileEditedEvent(
            path='src/app.py',
            root_dir='/tmp',
            content_hash='h1',
            diff='-old_line\n+new_line',
            truncated=True,
            tool_call_id='e1',
        )
    )
    await renderer.on_stream_event(_result('edit_file', 'e1'))

    # Second edit to the same file keeps unique file count = 1; write to a second file -> Modified 2 files.
    await renderer.on_stream_event(_call('edit_file', 'e2', path='src/app.py'))
    await renderer.on_stream_event(
        FileEditedEvent(
            path='src/app.py', root_dir='/tmp', content_hash='h1b', diff='', truncated=False, tool_call_id='e2'
        )
    )
    await renderer.on_stream_event(_result('edit_file', 'e2'))
    await renderer.on_stream_event(_call('write_file', 'w1', path='src/new.py'))
    await renderer.on_stream_event(
        FileChangeRequestedEvent(
            path='src/new.py',
            root_dir='/tmp',
            operation='write',
            diff='+brand_new',
            truncated=False,
            tool_call_id='w1',
        )
    )
    await renderer.on_stream_event(
        FileWrittenEvent(path='src/new.py', root_dir='/tmp', content_hash='h2', tool_call_id='w1')
    )
    await renderer.on_stream_event(_result('write_file', 'w1'))

    # Shell command with secret-masked output captured from tool result.
    await renderer.on_stream_event(_call('shell', 's1', command='pytest -q'))
    await renderer.on_stream_event(CommandStartedEvent(tool_call_id='s1', command='pytest -q', pid=42))
    await renderer.on_stream_event(CommandOutputEvent(tool_call_id='s1', text='raw secret\n'))
    await renderer.on_stream_event(
        CommandFinishedEvent(
            tool_call_id='s1',
            exit_code=0,
            pid=42,
            output_path='/tmp/out',
            status_path='/tmp/status',
            line_count=1,
            truncated=False,
        )
    )
    await renderer.on_stream_event(_result('shell', 's1', '1 passed in 0.1s\n[pid: 42]'))

    # Final reply starts empty and arrives via deltas (including an empty delta).
    await renderer.on_stream_event(PartStartEvent(index=5, part=TextPart('')))
    await renderer.on_stream_event(PartDeltaEvent(index=5, delta=TextPartDelta(content_delta='')))
    await renderer.on_stream_event(PartDeltaEvent(index=5, delta=TextPartDelta(content_delta='All fixed and green.')))
    await renderer.on_stream_event(PartEndEvent(index=5, part=TextPart('All fixed and green.')))
    await renderer.finish()
    assert renderer.rendered_text is True

    collapsed = _rows(surface, width=100)
    assert collapsed == [
        '> fix the bug',
        '',
        '● Modified 2 files (app.py, new.py)',
        '● Ran 1 command (pytest -q) · ctrl+o to expand',
        '',
        'All fixed and green.',
    ]
    # Cleared provisional text block stays empty when rendered at a different width.
    assert 'Let me check app.py.' not in '\n'.join(_rows(surface, width=80))
    assert 'Let me check app.py.' not in '\n'.join(collapsed)
    assert 'old_line' not in '\n'.join(collapsed)
    assert 'raw secret' not in '\n'.join(collapsed)

    # Ctrl+O expands intermediate text, full diffs, shell header, exit row, and masked output.
    surface.transcript.toggle_details()
    expanded = '\n'.join(_rows(surface, width=100))
    assert 'Let me check app.py.' in expanded
    assert '● edit_file src/app.py' in expanded
    assert '- old_line' in expanded and '+ new_line' in expanded
    assert 'Diff truncated.' in expanded
    assert '● write_file src/new.py' in expanded
    assert '+ brand_new' in expanded
    assert '● shell pytest -q' in expanded
    assert '  ⎿ exit 0 · 1 line' in expanded
    assert '    1 passed in 0.1s' in expanded
    assert 'raw secret' not in expanded
    assert expanded.index('Let me check app.py.') < expanded.index('● edit_file src/app.py')
    assert expanded.index('1 passed in 0.1s') < expanded.index('All fixed and green.')

    # Pressing Ctrl+O again collapses right back.
    surface.transcript.toggle_details()
    assert _rows(surface, width=100) == collapsed


async def test_long_turn_folds_middle_actions_and_surfaces_folded_failures() -> None:
    surface, renderer = _live(width=100)
    # Create 12 alternating groups -> head 3 + fold (6 groups) + tail 3 = 7 rows.
    await renderer.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('Initial plan')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=ThinkingPart('Initial plan')))
    await renderer.on_stream_event(_call('read_file', 'c1', path='a.py'))
    await renderer.on_stream_event(_result('read_file', 'c1'))
    await renderer.on_stream_event(_call('shell', 'c2', command='echo 1'))
    await renderer.on_stream_event(CommandStartedEvent(tool_call_id='c2', command='echo 1', pid=2))
    await renderer.on_stream_event(_result('shell', 'c2'))
    # Folded middle groups covering every fold noun (read, command, edit, mcp, tool, thought) + failure:
    await renderer.on_stream_event(_call('read_file', 'c3', path='b.py'))
    await renderer.on_stream_event(_result('read_file', 'c3'))
    await renderer.on_stream_event(_call('shell', 'c4', command='false'))
    await renderer.on_stream_event(CommandStartedEvent(tool_call_id='c4', command='false', pid=4))
    await renderer.on_stream_event(_result('shell', 'c4', 'boom', outcome='failed'))
    await renderer.on_stream_event(_call('edit_file', 'c5', path='b.py'))
    await renderer.on_stream_event(
        FileEditedEvent(path='b.py', root_dir='/tmp', content_hash='h5', diff='', truncated=False, tool_call_id='c5')
    )
    await renderer.on_stream_event(_result('edit_file', 'c5'))
    await renderer.on_stream_event(
        PartEndEvent(
            index=5,
            part=NativeToolCallPart(
                tool_name='mcp_server:srv',
                args={'action': 'call_tool', 'tool_name': 'ping', 'tool_args': {}},
                tool_call_id='c5m',
                provider_name='anthropic',
            ),
        )
    )
    await renderer.on_stream_event(
        PartStartEvent(
            index=6,
            part=NativeToolReturnPart(
                tool_name='mcp_server:srv',
                content={'content': [{'text': 'pong'}]},
                tool_call_id='c5m',
                provider_name='anthropic',
            ),
        )
    )
    await renderer.on_stream_event(_call('custom_lookup', 'c5t'))
    await renderer.on_stream_event(_result('custom_lookup', 'c5t'))
    await renderer.on_stream_event(PartStartEvent(index=6, part=ThinkingPart('Mid thought')))
    await renderer.on_stream_event(PartEndEvent(index=6, part=ThinkingPart('Mid thought')))
    # Tail 3 groups:
    await renderer.on_stream_event(_call('write_file', 'c6', path='c.py'))
    await renderer.on_stream_event(FileWrittenEvent(path='c.py', root_dir='/tmp', content_hash='h6', tool_call_id='c6'))
    await renderer.on_stream_event(_result('write_file', 'c6'))
    await renderer.on_stream_event(_call('shell', 'c7', command='pytest'))
    await renderer.on_stream_event(CommandStartedEvent(tool_call_id='c7', command='pytest', pid=7))
    await renderer.on_stream_event(_result('shell', 'c7'))
    await renderer.on_stream_event(PartStartEvent(index=9, part=ThinkingPart('Final wrap up')))
    await renderer.on_stream_event(PartEndEvent(index=9, part=ThinkingPart('Final wrap up')))
    await renderer.finish()

    lines = _rows(surface, width=140)
    assert len(lines) == 7
    assert lines == [
        '○ Thought (Initial plan)',
        '● Explored 1 file (a.py)',
        '● Ran 1 command (echo 1)',
        '… 6 more actions (1 read, 1 command, 1 edit, 1 MCP tool, 1 tool, 1 thought, 1 failed) …',
        '● Wrote 1 file (c.py)',
        '● Ran 1 command (pytest)',
        '○ Thought (Final wrap up) · ctrl+o to expand',
    ]

    # A long turn with zero folded failures omits the `, N failed` suffix.
    clean_surface, clean = _live(width=100)
    for index in range(8):
        if index % 2 == 0:
            await clean.on_stream_event(_call('read_file', f'ok-{index}', path=f'f{index}.py'))
            await clean.on_stream_event(_result('read_file', f'ok-{index}'))
        else:
            await clean.on_stream_event(_call('shell', f'ok-{index}', command=f'cmd {index}'))
            await clean.on_stream_event(
                CommandStartedEvent(tool_call_id=f'ok-{index}', command=f'cmd {index}', pid=index)
            )
            await clean.on_stream_event(_result('shell', f'ok-{index}'))
    await clean.finish()
    clean_lines = _rows(clean_surface, width=100)
    assert len(clean_lines) == 7
    assert clean_lines[3] == '… 2 more actions (1 command, 1 read) …'


async def test_width_resize_hint_truncation_and_theme_repaint() -> None:
    surface, renderer = _live(width=100)
    await renderer.on_stream_event(_call('shell', 's1', command='a_very_long_command_name_that_exceeds_fifty_columns'))
    await renderer.on_stream_event(
        CommandStartedEvent(tool_call_id='s1', command='a_very_long_command_name_that_exceeds_fifty_columns', pid=1)
    )
    await renderer.on_stream_event(_result('shell', 's1'))
    await renderer.finish()

    # Medium width keeps the expand hint by truncating the preview.
    medium = _rows(surface, width=55)
    assert len(medium) == 1
    assert medium[0].endswith(' · ctrl+o to expand')
    assert len(medium[0]) <= 55

    # Very narrow width drops the hint so the summary gets full room.
    narrow = _rows(surface, width=30)
    assert len(narrow) == 1
    assert 'ctrl+o to expand' not in narrow[0]
    assert narrow[0].startswith('● Ran 1 command')

    # Theme switch repaints the compact block in the new palette.
    with theme.use(lambda: 'default'):
        default_ansi = surface.transcript.frame(width=100, height=20).rows[0]
    with theme.use(lambda: 'tokyo_night'):
        themed_ansi = surface.transcript.frame(width=100, height=20).rows[0]
    assert default_ansi != themed_ansi


async def test_non_tty_buffers_turn_and_prints_compact_summary_before_final_reply() -> None:
    output = io.StringIO()
    console = Console(file=output, width=100, color_system=None)
    renderer = CompactStreamRenderer(console, stop_loading=lambda: None, smooth=False)
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('Intermediate note.')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('Intermediate note.')))
    await renderer.on_stream_event(_call('read_file', 'r1', path='src/a.py'))
    await renderer.on_stream_event(_result('read_file', 'r1'))
    await renderer.on_stream_event(PartStartEvent(index=1, part=TextPart('Final ')))
    await renderer.on_stream_event(PartDeltaEvent(index=1, delta=TextPartDelta(content_delta='reply.')))
    await renderer.on_stream_event(PartEndEvent(index=1, part=TextPart('Final reply.')))
    assert output.getvalue() == ''  # Buffered until turn end on non-TTY.
    await renderer.finish()

    text = output.getvalue()
    assert 'Intermediate note.' not in text
    assert 'ctrl+o to expand' not in text
    assert text == '● Explored 1 file (a.py)\n\nFinal reply.\n\n'

    # Non-TTY abort with no open text block flushes accumulated process cleanly.
    abort_out = io.StringIO()
    abort_renderer = CompactStreamRenderer(
        Console(file=abort_out, width=100, color_system=None),
        stop_loading=lambda: None,
        smooth=False,
    )
    await abort_renderer.on_stream_event(_call('shell', 's-empty', command=''))
    await abort_renderer.on_stream_event(CommandStartedEvent(tool_call_id='s-empty', command='', pid=1))
    await abort_renderer.abort()
    assert abort_out.getvalue() == '● Ran 1 command\n\n'


@pytest.fixture
def resumed_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Session[None, str]:
    """Build a prior session outside the async loop so `Path.resolve()` stays off the event loop."""
    monkeypatch.chdir(tmp_path)

    def read_file(path: str) -> str:
        return path

    return Session(
        Agent(TestModel(custom_output_text='resumed answer'), tools=[read_file]),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )


async def test_resume_history_replays_turns_in_compact_mode_with_ctrl_o(
    tmp_path: Path, resumed_session: Session[None, str]
) -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('first task')], run_id='r1'),
        ModelResponse(
            parts=[
                ThinkingPart('Checking files'),
                TextPart('Inspecting a.py first.'),
                ToolCallPart('read_file', {'path': 'src/a.py'}, tool_call_id='t1'),
            ],
            run_id='r1',
        ),
        ModelRequest(parts=[ToolReturnPart('read_file', 'contents', tool_call_id='t1')], run_id='r1'),
        ModelResponse(parts=[TextPart('First done.')], run_id='r1'),
        ModelRequest(parts=[UserPromptPart('second task')], run_id='r2'),
        ModelResponse(
            parts=[
                NativeToolCallPart(tool_name='web_search', tool_call_id='w1'),
                NativeToolReturnPart('web_search', [{'url': 'https://ai.pydantic.dev/'}], tool_call_id='w1'),
                TextPart('Second done.'),
            ],
            run_id='r2',
        ),
    ]
    surface, renderer = _live(width=100, smooth=False)
    await render_history(messages, console=renderer.console, renderer=renderer)
    assert _rows(surface, width=100) == [
        '> first task',
        '',
        '○ Thought (Checking files)',
        '● Explored 1 file (a.py) · ctrl+o to expand',
        '',
        'First done.',
        '',
        '> second task',
        '',
        '● Called 1 tool (web_search) · ctrl+o to expand',
        '',
        'Second done.',
    ]
    surface.transcript.toggle_details()
    expanded = '\n'.join(_rows(surface, width=100))
    assert 'Thinking Checking files' in expanded
    assert 'Inspecting a.py first.' in expanded
    assert '● read_file src/a.py' in expanded
    assert '  ⎿ 1 result: ai.pydantic.dev' in expanded

    # End-to-end startup `--resume` honors `Settings.transcript = 'compact'`.
    await resumed_session.prompt('check file')
    out = io.StringIO()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text('/exit\r')
        await chat(
            Agent(TestModel()),
            deps=None,
            console=Console(file=out, width=100),
            store=SettingsStore(tmp_path / 'settings.db'),
            settings=Settings(model=None, session_namer=False, transcript='compact'),
            resume=resumed_session.summary.id,
        )
    assert '● Explored 1 file (a)\n\nresumed answer' in out.getvalue()


async def test_plugin_rendered_tool_call_and_delegations() -> None:
    def render_note(event: AgentStreamEvent) -> RenderableType | None:
        if isinstance(event, FunctionToolCallEvent) and event.part.tool_name == 'ask_user_question':
            return Text('Question shown')
        return None

    surface, renderer = _live(width=100, renderers=(render_note,))

    # Intermediate text before plugin-rendered tool call folds into note-only block before plugin output.
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('About to ask you.')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('About to ask you.')))
    await renderer.on_stream_event(_call('ask_user_question', 'q1', prompt='Continue?'))
    assert _rows(surface) == [
        '○ 1 intermediate note (About to ask you.) · ctrl+o to expand',
        '',
        'Question shown',
    ]

    # Delegations and unrelated capability events stay out of the compact block.
    await renderer.on_stream_event(DelegationCallStartedEvent(call=ToolCallPart('delegate', {}, tool_call_id='d__0')))
    await renderer.on_stream_event(DelegationToolCallEvent(part=ToolCallPart('delegate', {}, tool_call_id='d1')))
    await renderer.on_stream_event(_result('delegate', 'd1'))
    await renderer.on_stream_event(_UnrelatedEvent())
    assert _rows(surface, width=100) == [
        '○ 1 intermediate note (About to ask you.) · ctrl+o to expand',
        '',
        'Question shown',
    ]
    await renderer.finish()


async def test_anonymous_and_background_shell_events() -> None:
    surface, renderer = _live(width=100)

    # Standalone CommandFinishedEvent before any shell call is ignored.
    await renderer.on_stream_event(
        CommandFinishedEvent(
            tool_call_id='no-such-shell',
            exit_code=0,
            pid=99,
            output_path='/tmp/none',
            status_path='/tmp/none',
            line_count=0,
            truncated=False,
        )
    )

    # Standalone CommandStartedEvent (with and without id) + background/zero-line/failing CommandFinishedEvent.
    await renderer.on_stream_event(CommandStartedEvent(tool_call_id=None, command='\n   \n', pid=7))
    # Interleave a non-shell call so `_latest_shell` skips past it.
    await renderer.on_stream_event(_call('read_file', 'r-between', path='mid.py'))
    await renderer.on_stream_event(_result('read_file', 'r-between'))
    await renderer.on_stream_event(
        CommandFinishedEvent(
            tool_call_id=None,
            exit_code=None,
            pid=7,
            output_path='/tmp/bg.log',
            status_path='/tmp/bg.status',
            line_count=2,
            truncated=False,
        )
    )
    # Anonymous finished command turns green (`done=True`) without needing a tool result.
    console = Console(force_terminal=True, color_system='truecolor')
    bg_dot = (
        Text.from_ansi(surface.transcript.frame(width=100, height=20).rows[0]).get_style_at_offset(console, 0).color
    )
    assert bg_dot == console.get_style(theme.SUCCESS).color

    await renderer.on_stream_event(CommandStartedEvent(tool_call_id='rc_bad__0', command='\n  echo hi', pid=8))
    await renderer.on_stream_event(
        CommandFinishedEvent(
            tool_call_id='rc_bad__0',
            exit_code=2,
            pid=8,
            output_path='/tmp/fail.log',
            status_path='/tmp/fail.status',
            line_count=0,
            truncated=False,
        )
    )
    await renderer.on_stream_event(_result('shell', 'rc_bad__0', 'command failed', outcome='failed'))
    await renderer.on_stream_event(CommandStartedEvent(tool_call_id='direct-fail', command='exit 3', pid=9))
    await renderer.on_stream_event(
        CommandFinishedEvent(
            tool_call_id='direct-fail',
            exit_code=3,
            pid=9,
            output_path='/tmp/fail2.log',
            status_path='/tmp/fail2.status',
            line_count=0,
            truncated=False,
        )
    )

    # Expand mid-turn before `finish()` (trailing_blank=False), then finish.
    surface.transcript.toggle_details()
    assert '● shell' in '\n'.join(_rows(surface, width=100))
    surface.transcript.toggle_details()
    await renderer.finish()

    surface.transcript.toggle_details()
    expanded = '\n'.join(_rows(surface, width=100))
    assert '  ⎿ running in background · 2 lines · log /tmp/bg.log' in expanded
    assert '  ⎿ exit 2' in expanded
    assert '  ⎿ command failed' in expanded


async def test_anonymous_file_change_dedup_refusal_and_orphan_results() -> None:
    surface, renderer = _live(width=100)

    # Non-string args stay generic, and anonymous FileChangeRequestedEvent + FileEditedEvent merge into one entry.
    await renderer.on_stream_event(_call('shell', 's-bad-args', command=123))
    await renderer.on_stream_event(_result('shell', 's-bad-args'))
    await renderer.on_stream_event(
        FileChangeRequestedEvent(
            path='edited.py',
            root_dir='/tmp',
            operation='edit',
            diff='-a\n+b',
            truncated=False,
            tool_call_id=None,
        )
    )
    await renderer.on_stream_event(
        FileEditedEvent(
            path='edited.py', root_dir='/tmp', content_hash='h', diff='-a\n+b', truncated=False, tool_call_id=None
        )
    )
    await renderer.on_stream_event(
        FileChangeRequestedEvent(
            path='denied.py',
            root_dir='/tmp',
            operation='write',
            diff='+no',
            truncated=False,
            cancelled=True,
            cancel_reason='user declined',
            tool_call_id='w-denied',
        )
    )
    await renderer.on_stream_event(
        FileWrittenEvent(path='denied.py', root_dir='/tmp', content_hash='h', tool_call_id='w-denied')
    )
    await renderer.on_stream_event(_result('write_file', 'w-denied'))
    # `create_directory` FileChangeRequestedEvent stays a generic tool call rather than reporting `Edited 1 file`.
    await renderer.on_stream_event(_call('create_directory', 'dir-1', path='src/new_dir'))
    await renderer.on_stream_event(
        FileChangeRequestedEvent(
            path='src/new_dir',
            root_dir='/tmp',
            operation='create_directory',
            diff='',
            truncated=False,
            tool_call_id='dir-1',
        )
    )
    await renderer.on_stream_event(_result('create_directory', 'dir-1'))
    await renderer.on_stream_event(_result('ghost_tool', 'orphan-ok'))  # Ignored on success.
    await renderer.on_stream_event(
        _result('ghost_tool', 'orphan-err', 'invalid', outcome='retried', retry=RetryInfo(cause='validation_error'))
    )
    # Sandbox child id without `__` prefix is handled harmlessly, and pending run_code flushes on close.
    await renderer.on_stream_event(
        SandboxCallStartedEvent(call=ToolCallPart('read_file', {'path': 'x.py'}, tool_call_id='plain'))
    )
    await renderer.on_stream_event(_call('run_code', 'rc-pending', code='x = 1'))

    # Empty text part at turn end is cleared cleanly.
    await renderer.on_stream_event(PartStartEvent(index=8, part=TextPart('')))
    await renderer.on_stream_event(PartEndEvent(index=8, part=TextPart('')))
    await renderer.finish()

    collapsed = '\n'.join(_rows(surface, width=100))
    assert '● Modified 2 files · 1 failed (edited.py, denied.py)' in collapsed
    assert '● Called 2 tools · 1 failed (create_directory, ghost_tool)' in collapsed

    surface.transcript.toggle_details()
    expanded = '\n'.join(_rows(surface, width=100))
    assert expanded.count('● edit_file edited.py') == 1
    assert '- a' in expanded and '+ b' in expanded
    assert '● write_file denied.py' in expanded
    assert '  ⎿ refused: user declined' in expanded
    assert '  ⎿ invalid arguments' in expanded

    # `CompactTranscript.add_note` ignores blank notes and `add_tool_call` ignores wrapped `run_code`.
    compact = CompactTranscript(Console(file=io.StringIO(), width=100), render_markdown=render_markdown)
    compact.add_note('   ')
    compact.note_sandbox_parent('already__0')
    compact.add_tool_call(_call('run_code', 'already', code='pass'))
    compact.add_tool_result(_result('read_file', 'untracked'))
    assert not compact.has_entries


async def test_mid_turn_surface_switches_and_abort_paths() -> None:
    # 1. Mid-turn surface switch closes old surface block, starts fresh on new surface, and abort freezes partial reply.
    _, renderer = _live(width=100)
    await renderer.on_stream_event(_call('read_file', 'r-before-switch', path='before.py'))
    other = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    renderer.console.file = other
    await renderer.on_stream_event(_call('read_file', 'r-other', path='other.py'))
    await renderer.on_stream_event(PartStartEvent(index=9, part=TextPart('Partial reply\n')))
    await renderer.abort()
    assert '● Explored 1 file (other.py) · ctrl+o to expand' in _rows(other, width=100)
    assert 'Partial reply' in _rows(other, width=100)

    # 2. Smooth live streaming: folding whitespace-only provisional text and aborting an active writer.
    smooth_surface, smooth_renderer = _live(width=100, smooth=True)
    await smooth_renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('   ')))
    await smooth_renderer.on_stream_event(_call('read_file', 's-r1', path='smooth.py'))
    await smooth_renderer.on_stream_event(_result('read_file', 's-r1'))
    await smooth_renderer.on_stream_event(PartStartEvent(index=1, part=TextPart('Streaming reply\n')))
    await smooth_renderer.abort()
    assert '● Explored 1 file (smooth.py) · ctrl+o to expand' in _rows(smooth_surface, width=100)

    # 3. Mid-turn surface switch while streaming text continues seamlessly on the new surface without duplicating buffer.
    _, switch_renderer = _live(width=100)
    switch_b = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    await switch_renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('First half ')))
    switch_renderer.console.file = switch_b
    await switch_renderer.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='second half')))
    await switch_renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('First half second half')))
    await switch_renderer.on_stream_event(_call('read_file', 'r-after-switch', path='after.py'))
    await switch_renderer.on_stream_event(_result('read_file', 'r-after-switch'))
    await switch_renderer.finish()
    switch_b.transcript.toggle_details()
    assert '\n'.join(_rows(switch_b, width=100)).count('First half') == 1

    # 4. Non-TTY abort retains both accumulated process summary and buffered partial reply.
    abort_out = io.StringIO()
    abort_non_tty = CompactStreamRenderer(
        Console(file=abort_out, width=100, color_system=None),
        stop_loading=lambda: None,
        smooth=False,
    )
    await abort_non_tty.on_stream_event(_call('read_file', 'r-ab', path='a.py'))
    await abort_non_tty.on_stream_event(_result('read_file', 'r-ab'))
    await abort_non_tty.on_stream_event(PartStartEvent(index=0, part=TextPart('Partial non-tty reply.')))
    await abort_non_tty.abort()
    assert abort_out.getvalue() == '● Explored 1 file (a.py)\n\nPartial non-tty reply.\n\n'


async def test_steering_and_plugin_rendered_parts_in_compact_mode() -> None:
    # Mid-stream steering during live text and compact thinking.
    surface, renderer = _live(width=100)
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('First ')))
    await renderer.echo_prompt('steer text')
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='continued.')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('First continued.')))
    await renderer.finish()
    await renderer.on_stream_event(PartStartEvent(index=1, part=ThinkingPart('Plan A')))
    await renderer.echo_prompt('steer thinking')
    await renderer.on_stream_event(PartDeltaEvent(index=1, delta=ThinkingPartDelta(content_delta='Plan B')))
    await renderer.on_stream_event(PartEndEvent(index=1, part=ThinkingPart('Plan APlan B')))
    await renderer.finish()
    rendered = '\n'.join(_rows(surface, width=100))
    assert 'First' in rendered and '> steer text' in rendered and 'continued.' in rendered
    assert '○ Thought (Plan A)' in rendered and '> steer thinking' in rendered and '○ Thought (Plan B)' in rendered

    # Mid-stream steering on a non-TTY console stays buffered cleanly.
    non_tty_out = io.StringIO()
    non_tty = CompactStreamRenderer(
        Console(file=non_tty_out, width=100, color_system=None),
        stop_loading=lambda: None,
        smooth=False,
    )
    await non_tty.on_stream_event(PartStartEvent(index=0, part=TextPart('Part one.')))
    await non_tty.echo_prompt('steer non-tty')
    await non_tty.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='Part two.')))
    await non_tty.on_stream_event(PartEndEvent(index=0, part=TextPart('Part one.Part two.')))
    await non_tty.finish()
    assert non_tty_out.getvalue() == 'Part one.\n\n> steer non-tty\n\nPart two.\n\n'

    # Plugin-rendered PartStartEvent(TextPart) and PartStartEvent(ThinkingPart) on live and non-TTY consoles.
    def render_part_start(event: AgentStreamEvent) -> RenderableType | None:
        if isinstance(event, PartStartEvent) and isinstance(event.part, (TextPart, ThinkingPart)):
            return Text('Banner')
        return None

    plugin_surface, plugin_renderer = _live(width=100, renderers=(render_part_start,))
    await plugin_renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('ignored')))
    await plugin_renderer.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='after banner')))
    await plugin_renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('after banner')))
    await plugin_renderer.finish()
    await plugin_renderer.on_stream_event(PartStartEvent(index=1, part=ThinkingPart('ignored')))
    await plugin_renderer.on_stream_event(
        PartDeltaEvent(index=1, delta=ThinkingPartDelta(content_delta='deep thought'))
    )
    await plugin_renderer.on_stream_event(PartEndEvent(index=1, part=ThinkingPart('deep thought')))
    await plugin_renderer.finish()
    plugin_rows = '\n'.join(_rows(plugin_surface, width=100))
    assert 'Banner' in plugin_rows and 'after banner' in plugin_rows and '○ Thought (deep thought)' in plugin_rows

    # Plugin-rendered PartStartEvent(TextPart) on non-TTY and PartStartEvent(ThinkingPart) with show_thinking=False.
    non_tty_plugin_out = io.StringIO()
    non_tty_plugin = CompactStreamRenderer(
        Console(file=non_tty_plugin_out, width=100, color_system=None),
        stop_loading=lambda: None,
        show_thinking=False,
        renderers=(render_part_start,),
        smooth=False,
    )
    await non_tty_plugin.on_stream_event(PartStartEvent(index=0, part=TextPart('ignored')))
    await non_tty_plugin.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='body')))
    await non_tty_plugin.on_stream_event(PartEndEvent(index=0, part=TextPart('body')))
    await non_tty_plugin.on_stream_event(PartStartEvent(index=1, part=ThinkingPart('ignored')))
    await non_tty_plugin.on_stream_event(PartDeltaEvent(index=1, delta=ThinkingPartDelta(content_delta='hidden')))
    await non_tty_plugin.finish()
    assert 'Banner' in non_tty_plugin_out.getvalue() and 'body' in non_tty_plugin_out.getvalue()
    assert 'hidden' not in non_tty_plugin_out.getvalue()


async def test_pause_and_mid_turn_plugin_renderables_preserve_in_flight_correlation() -> None:
    # 1. Permission picker (`pause()`) between call and result keeps one block and keeps `run_code` hidden.
    surface, renderer = _live(width=100)
    await renderer.on_stream_event(_call('run_code', 'rc1', code='await shell(command="rm -rf tmp")'))
    await renderer.on_stream_event(
        SandboxCallStartedEvent(call=ToolCallPart('shell', {'command': 'rm -rf tmp'}, tool_call_id='rc1__0'))
    )
    await renderer.pause()  # Simulates `take_screen()` for permission prompt.
    await renderer.on_stream_event(CommandStartedEvent(tool_call_id='rc1__0', command='rm -rf tmp', pid=11))
    await renderer.on_stream_event(
        CommandFinishedEvent(
            tool_call_id='rc1__0',
            exit_code=0,
            pid=11,
            output_path='/tmp/o',
            status_path='/tmp/s',
            line_count=1,
            truncated=False,
        )
    )
    await renderer.on_stream_event(
        SandboxCallFinishedEvent(result=ToolReturnPart('shell', 'removed\n[pid: 11]', tool_call_id='rc1__0'))
    )
    await renderer.on_stream_event(_result('run_code', 'rc1'))
    await renderer.finish()

    assert _rows(surface, width=100) == ['● Ran 1 command (rm -rf tmp) · ctrl+o to expand']
    console = Console(force_terminal=True, color_system='truecolor')
    dot = Text.from_ansi(surface.transcript.frame(width=100, height=20).rows[0]).get_style_at_offset(console, 0).color
    assert dot == console.get_style(theme.SUCCESS).color

    # `pause()` in full mode finishes open output as usual.
    full_out = io.StringIO()
    full_renderer = StreamRenderer(Console(file=full_out, width=80), stop_loading=lambda: None, tool_calls='grouped')
    await full_renderer.on_stream_event(_call('shell', 's1', command='ls'))
    await full_renderer.pause()
    assert full_out.getvalue() == '● shell 1\n\n'

    # 2. Mid-turn non-tool plugin renderable folds provisional text and keeps earlier call correlation intact.
    def render_notice(event: AgentStreamEvent) -> RenderableType | None:
        return Text('Cache notice') if isinstance(event, _UnrelatedEvent) else None

    mid_surface, mid_renderer = _live(width=100, renderers=(render_notice,))
    await mid_renderer.on_stream_event(_call('shell', 's-late', command='pytest'))
    await mid_renderer.on_stream_event(CommandStartedEvent(tool_call_id='s-late', command='pytest', pid=12))
    await mid_renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('Intermediate note.')))
    await mid_renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('Intermediate note.')))
    await mid_renderer.on_stream_event(_UnrelatedEvent())
    # Result for `s-late` arrives AFTER the plugin renderable closed the earlier visual block.
    await mid_renderer.on_stream_event(_result('shell', 's-late', 'failed test', outcome='failed'))
    await mid_renderer.on_stream_event(PartStartEvent(index=1, part=TextPart('Final reply.')))
    await mid_renderer.on_stream_event(PartEndEvent(index=1, part=TextPart('Final reply.')))
    await mid_renderer.finish()

    mid_rows = _rows(mid_surface, width=100)
    assert mid_rows == [
        '● Ran 1 command · 1 failed (pytest) · ctrl+o to expand',
        '',
        'Cache notice',
        '',
        'Final reply.',
    ]
    assert 'Intermediate note.' not in '\n'.join(mid_rows)
    first_dot = (
        Text.from_ansi(mid_surface.transcript.frame(width=100, height=20).rows[0]).get_style_at_offset(console, 0).color
    )
    assert first_dot == console.get_style(theme.ERROR).color


async def test_distinct_files_with_same_basename_empty_thinking_order_and_memory_bounds() -> None:
    # Distinct files sharing a basename count as 2 files and disambiguate with parent dir.
    surface, renderer = _live(width=100)
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('Before thinking.')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('Before thinking.')))
    # Empty thinking start followed by delta keeps chronological order: note BEFORE thinking.
    await renderer.on_stream_event(PartStartEvent(index=1, part=ThinkingPart('')))
    await renderer.on_stream_event(PartDeltaEvent(index=1, delta=ThinkingPartDelta(content_delta='After note.')))
    await renderer.on_stream_event(PartEndEvent(index=1, part=ThinkingPart('After note.')))
    await renderer.on_stream_event(_call('edit_file', 'e1', path='src/a/__init__.py'))
    await renderer.on_stream_event(
        FileEditedEvent(
            path='src/a/__init__.py', root_dir='/tmp', content_hash='h1', diff='', truncated=False, tool_call_id='e1'
        )
    )
    await renderer.on_stream_event(_result('edit_file', 'e1'))
    await renderer.on_stream_event(_call('edit_file', 'e2', path='src/b/__init__.py'))
    await renderer.on_stream_event(
        FileEditedEvent(
            path='src/b/__init__.py', root_dir='/tmp', content_hash='h2', diff='', truncated=False, tool_call_id='e2'
        )
    )
    await renderer.on_stream_event(_result('edit_file', 'e2'))
    await renderer.finish()

    assert _rows(surface, width=100) == [
        '○ Thought (After note.)',
        '● Edited 2 files (a/__init__.py, b/__init__.py) · ctrl+o to expand',
    ]
    surface.transcript.toggle_details()
    expanded = '\n'.join(_rows(surface, width=100))
    assert expanded.index('Before thinking.') < expanded.index('Thinking After note.')

    # Many updates use `MarkdownBlock.invalidate()` so `block.source` never grows or freezes,
    # while `max_expanded_chars` bounds retained diff payloads.
    tiny_surface = PromptSurface(output=io.StringIO(), size=lambda: (80, 20), transcript=TranscriptBuffer(max_chars=80))
    tiny_console = Console(file=tiny_surface, force_terminal=True, color_system=None, width=80)
    compact = CompactTranscript(tiny_console, render_markdown=render_markdown, max_expanded_chars=12)
    for index in range(100):
        compact.add_tool_call(_call('edit_file', f'ef-{index}', path=f'f{index}.py'))
        compact.handle_capability(
            FileEditedEvent(
                path=f'f{index}.py',
                root_dir='/tmp',
                content_hash='h',
                diff='-' + 'x' * 50,
                truncated=False,
                tool_call_id=f'ef-{index}',
            )
        )
    compact.close(trailing_blank=True)
    tiny_rows = _rows(tiny_surface, width=80)
    assert len(tiny_rows) == 1
    assert tiny_rows[0].startswith('● Edited 100 files (+96 · ')
    tiny_surface.transcript.toggle_details()
    assert 'Diff truncated.' in '\n'.join(_rows(tiny_surface, width=80))

    # Root-level paths disambiguate cleanly without double leading slashes.
    root_surface, root_renderer = _live(width=100)
    await root_renderer.on_stream_event(_call('edit_file', 'e-root', path='/foo.py'))
    await root_renderer.on_stream_event(
        FileEditedEvent(
            path='/foo.py', root_dir='/', content_hash='hr', diff='', truncated=False, tool_call_id='e-root'
        )
    )
    await root_renderer.on_stream_event(_result('edit_file', 'e-root'))
    await root_renderer.on_stream_event(_call('edit_file', 'e-sub', path='src/foo.py'))
    await root_renderer.on_stream_event(
        FileEditedEvent(
            path='src/foo.py', root_dir='/', content_hash='hs', diff='', truncated=False, tool_call_id='e-sub'
        )
    )
    await root_renderer.on_stream_event(_result('edit_file', 'e-sub'))
    await root_renderer.finish()
    assert _rows(root_surface, width=100) == ['● Edited 2 files (/foo.py, src/foo.py) · ctrl+o to expand']


async def test_active_thinking_surface_switches_in_flight_steering_and_off_surface_transitions() -> None:
    # 1. `print_renderable()` during active compact thinking ends it cleanly; subsequent deltas do not crash.
    surface, renderer = _live(width=100)
    await renderer.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('Thinking A')))
    await renderer.print_renderable(Text('Task row'))
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='ignored tail')))
    await renderer.finish()
    assert _rows(surface, width=100) == ['○ Thought (Thinking A) · ctrl+o to expand', '', 'Task row']

    # 2. Surface switch during active compact thinking finishes block_A on surface_A (not duplicated on surface_B)
    #    and continues subsequent thinking deltas onto surface_B.
    surf_a, switch_renderer = _live(width=100)
    surf_b = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    await switch_renderer.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('On A')))
    switch_renderer.console.file = surf_b
    await switch_renderer.on_stream_event(PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='On B')))
    await switch_renderer.on_stream_event(PartEndEvent(index=0, part=ThinkingPart('On AOn B')))
    await switch_renderer.finish()
    assert _rows(surf_a, width=100) == ['○ Thought (On A) · ctrl+o to expand']
    assert _rows(surf_b, width=100) == ['○ Thought (On B) · ctrl+o to expand']

    # 3. Mid-turn steering (`echo_prompt`) while a wrapped tool is in flight keeps correlation intact.
    steer_surface, steer_renderer = _live(width=100)
    await steer_renderer.on_stream_event(_call('run_code', 'rc-steer', code='await shell(command="echo run")'))
    await steer_renderer.on_stream_event(
        SandboxCallStartedEvent(call=ToolCallPart('shell', {'command': 'echo run'}, tool_call_id='rc-steer__0'))
    )
    await steer_renderer.on_stream_event(CommandStartedEvent(tool_call_id='rc-steer__0', command='echo run', pid=21))
    await steer_renderer.echo_prompt('follow up')
    await steer_renderer.on_stream_event(
        SandboxCallFinishedEvent(result=ToolReturnPart('shell', 'done', tool_call_id='rc-steer__0'))
    )
    await steer_renderer.on_stream_event(_result('run_code', 'rc-steer'))
    await steer_renderer.finish()
    assert _rows(steer_surface, width=100) == [
        '● Ran 1 command (echo run) · ctrl+o to expand',
        '',
        '> follow up',
    ]
    console = Console(force_terminal=True, color_system='truecolor')
    steer_dot = (
        Text.from_ansi(steer_surface.transcript.frame(width=100, height=20).rows[0])
        .get_style_at_offset(console, 0)
        .color
    )
    assert steer_dot == console.get_style(theme.SUCCESS).color

    # 4. Off-surface call (`NOWHERE`) -> `print_renderable()` -> attach `PromptSurface` -> late result
    #    never creates an empty block or crashes, and off-surface provisional text flushes onto the attached surface.
    hidden_out = io.StringIO()
    hidden_console = Console(file=hidden_out, force_terminal=True, color_system=None, width=100)
    hidden_renderer = CompactStreamRenderer(hidden_console, stop_loading=lambda: None, smooth=False)
    await hidden_renderer.on_stream_event(_call('shell', 'off-1', command='echo bg'))
    await hidden_renderer.print_renderable(Text('Notice while hidden'))
    await hidden_renderer.on_stream_event(PartStartEvent(index=2, part=TextPart('Hidden reply.')))
    await hidden_renderer.on_stream_event(PartEndEvent(index=2, part=TextPart('Hidden reply.')))
    attached = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    hidden_console.file = attached
    await hidden_renderer.on_stream_event(_result('shell', 'off-1', 'ok'))
    await hidden_renderer.finish()
    assert _rows(attached, width=100) == ['Hidden reply.']

    # 5. Direct `print_renderable()` while live provisional text is open flushes it with blank separation.
    sep_surface, sep_renderer = _live(width=100)
    await sep_renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('Working reply.')))
    await sep_renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('Working reply.')))
    await sep_renderer.print_renderable(Text('Background task finished'))
    await sep_renderer.finish()
    assert _rows(sep_surface, width=100) == ['Working reply.', '', 'Background task finished']


async def test_attach_prompt_surface_materializes_hidden_compact_state_in_order() -> None:
    # 1. Hidden thinking + tool call -> attach PromptSurface -> TextPart -> finish():
    #    expandable process block appears above the reply with a blank line, and expands via Ctrl+O.
    console = Console(file=io.StringIO(), force_terminal=True, color_system=None, width=100)
    renderer = CompactStreamRenderer(console, stop_loading=lambda: None, smooth=False)
    await renderer.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('Investigating')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=ThinkingPart('Investigating')))
    await renderer.on_stream_event(_call('read_file', 'r1', path='src/app.py'))
    await renderer.on_stream_event(_result('read_file', 'r1'))
    attached = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console.file = attached
    await renderer.on_stream_event(PartStartEvent(index=1, part=TextPart('Final answer.')))
    await renderer.on_stream_event(PartEndEvent(index=1, part=TextPart('Final answer.')))
    await renderer.finish()

    assert _rows(attached, width=100) == [
        '○ Thought (Investigating)',
        '● Explored 1 file (app.py) · ctrl+o to expand',
        '',
        'Final answer.',
    ]
    attached.transcript.mark_printed()
    assert attached.transcript.printed_details()
    attached.transcript.toggle_details()
    expanded = '\n'.join(_rows(attached, width=100))
    assert 'Thinking Investigating' in expanded
    assert 'read_file src/app.py' in expanded
    assert expanded.index('read_file src/app.py') < expanded.index('Final answer.')

    # 2. Hidden tool call -> attach PromptSurface -> finish() directly materializes an expandable block.
    console2 = Console(file=io.StringIO(), force_terminal=True, color_system=None, width=100)
    renderer2 = CompactStreamRenderer(console2, stop_loading=lambda: None, smooth=False)
    await renderer2.on_stream_event(_call('shell', 's1', command='ls'))
    await renderer2.on_stream_event(CommandStartedEvent(tool_call_id='s1', command='ls', pid=31))
    await renderer2.on_stream_event(_result('shell', 's1', 'ok'))
    attached2 = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console2.file = attached2
    await renderer2.finish()

    assert _rows(attached2, width=100) == ['● Ran 1 command (ls) · ctrl+o to expand']
    attached2.transcript.mark_printed()
    assert attached2.transcript.printed_details()
    attached2.transcript.toggle_details()
    assert 'shell ls' in '\n'.join(_rows(attached2, width=100))

    # 3. Hidden TextPart -> attach PromptSurface -> second TextPart -> finish() preserves chronological order;
    #    an empty off-surface TextPart emits nothing.
    console3 = Console(file=io.StringIO(), force_terminal=True, color_system=None, width=100)
    renderer3 = CompactStreamRenderer(console3, stop_loading=lambda: None, smooth=False)
    await renderer3.on_stream_event(PartStartEvent(index=0, part=TextPart('')))
    await renderer3.on_stream_event(PartEndEvent(index=0, part=TextPart('')))
    await renderer3.on_stream_event(PartStartEvent(index=1, part=TextPart('First part.')))
    await renderer3.on_stream_event(PartEndEvent(index=1, part=TextPart('First part.')))
    attached3 = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console3.file = attached3
    await renderer3.on_stream_event(PartStartEvent(index=2, part=TextPart('Second part.')))
    await renderer3.on_stream_event(PartEndEvent(index=2, part=TextPart('Second part.')))
    await renderer3.finish()
    rows3 = _rows(attached3, width=100)
    assert rows3 == ['First part.', '', 'Second part.']

    # 4. Hidden in-flight call -> attach PromptSurface -> print_renderable() -> late failure updates earlier block.
    console4 = Console(file=io.StringIO(), force_terminal=True, color_system='truecolor', width=100)
    renderer4 = CompactStreamRenderer(console4, stop_loading=lambda: None, smooth=False)
    await renderer4.on_stream_event(_call('shell', 's-bg', command='pytest'))
    await renderer4.on_stream_event(CommandStartedEvent(tool_call_id='s-bg', command='pytest', pid=32))
    attached4 = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    console4.file = attached4
    await renderer4.print_renderable(Text('Attached notice'))
    await renderer4.on_stream_event(_result('shell', 's-bg', 'failed', outcome='failed'))
    await renderer4.finish()
    assert _rows(attached4, width=100) == [
        '● Ran 1 command · 1 failed (pytest) · ctrl+o to expand',
        '',
        'Attached notice',
    ]
    dot4 = (
        Text.from_ansi(attached4.transcript.frame(width=100, height=20).rows[0]).get_style_at_offset(console4, 0).color
    )
    assert dot4 == console4.get_style(theme.ERROR).color

    # 5. PromptSurface -> NOWHERE -> PromptSurface mid-TextPart keeps order, writes nothing to NOWHERE,
    #    and emits a single trailing blank line.
    surf5, renderer5 = _live(width=100)
    hidden5 = io.StringIO()
    await renderer5.on_stream_event(PartStartEvent(index=0, part=TextPart('Line 1\nPart ')))
    renderer5.console.file = hidden5
    await renderer5.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='middle ')))
    renderer5.console.file = surf5
    await renderer5.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='tail.')))
    await renderer5.on_stream_event(PartEndEvent(index=0, part=TextPart('Line 1\nPart middle tail.')))
    await renderer5.finish()
    assert hidden5.getvalue() == ''
    assert _rows(surf5, width=100) == ['Line 1', 'Part middle tail.']
    assert surf5.transcript.printed(width=100) == 'Line 1\nPart middle tail.\n\n'

    # 6. PromptSurface A -> PromptSurface B mid-TextPart continues streaming onto surface B.
    surf6_a, renderer6 = _live(width=100)
    surf6_b = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    await renderer6.on_stream_event(PartStartEvent(index=0, part=TextPart('On A\n')))
    renderer6.console.file = surf6_b
    await renderer6.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='On B')))
    await renderer6.on_stream_event(PartEndEvent(index=0, part=TextPart('On A\nOn B')))
    await renderer6.finish()
    assert _rows(surf6_a, width=100) == ['On A']
    assert _rows(surf6_b, width=100) == ['On B']


async def test_terminal_control_sequences_are_escaped() -> None:
    out = io.StringIO()
    console = Console(file=out, width=100, color_system=None)
    renderer = CompactStreamRenderer(console, stop_loading=lambda: None, smooth=False)
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('clean \x1b[2J\x07\ufdd2tail')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=TextPart('clean \x1b[2J\x07\ufdd2tail')))
    await renderer.finish()
    assert '\x1b[2J' not in out.getvalue()
    assert '\x07' not in out.getvalue()
    assert '\ufdd2' not in out.getvalue()
    assert '\\x1b[2J' in out.getvalue()

    surf_esc, rend_esc = _live(width=100)
    await rend_esc.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('plan \x1b[31mred')))
    await rend_esc.on_stream_event(PartEndEvent(index=0, part=ThinkingPart('plan \x1b[31mred')))
    await rend_esc.on_stream_event(PartStartEvent(index=1, part=TextPart('note \x1b[2Jwipe')))
    await rend_esc.on_stream_event(PartEndEvent(index=1, part=TextPart('note \x1b[2Jwipe')))
    await rend_esc.on_stream_event(_call('read_file', 'r1', path='a.py'))
    await rend_esc.on_stream_event(_result('read_file', 'r1'))
    await rend_esc.finish()
    surf_esc.transcript.toggle_details()
    expanded_ansi = '\n'.join(surf_esc.transcript.frame(width=100, height=30).rows)
    assert '\x1b[2J' not in expanded_ansi
    assert '\\x1b[31m' in expanded_ansi
    assert '\\x1b[2J' in expanded_ansi


async def test_tool_arg_chars_hides_or_clips_arguments() -> None:
    # `display.tool_arg_chars = 0` hides expanded tool arguments, `file_info` paths, and `search_files` patterns.
    surf_hide = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    rend_hide = CompactStreamRenderer(
        Console(file=surf_hide, force_terminal=True, color_system=None, width=100),
        stop_loading=lambda: None,
        tool_arg_chars=0,
        smooth=False,
    )
    await rend_hide.on_stream_event(_call('run_code', 'rc0', code='secret = "token"\nprint(secret)'))
    await rend_hide.on_stream_event(_result('run_code', 'rc0', 'ok'))
    await rend_hide.finish()
    assert _rows(surf_hide, width=100) == ['● Called 1 tool (run_code) · ctrl+o to expand']
    surf_hide.transcript.toggle_details()
    assert 'secret' not in '\n'.join(_rows(surf_hide, width=100))

    surf_zero = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    rend_zero = CompactStreamRenderer(
        Console(file=surf_zero, force_terminal=True, color_system=None, width=100),
        stop_loading=lambda: None,
        tool_arg_chars=0,
        smooth=False,
    )
    await rend_zero.on_stream_event(_call('file_info', 'fi0', path='secret/creds.json'))
    await rend_zero.on_stream_event(_result('file_info', 'fi0'))
    await rend_zero.on_stream_event(_call('search_files', 'sf0', pattern='PRIVATE_KEY'))
    await rend_zero.on_stream_event(_result('search_files', 'sf0'))
    await rend_zero.finish()
    assert _rows(surf_zero, width=100) == ['● Explored 1 file, 1 search · ctrl+o to expand']

    surf_clip = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    rend_clip = CompactStreamRenderer(
        Console(file=surf_clip, force_terminal=True, color_system=None, width=100),
        stop_loading=lambda: None,
        tool_arg_chars=6,
        smooth=False,
    )
    await rend_clip.on_stream_event(_call('search_files', 'sf1', pattern='very_long_pattern'))
    await rend_clip.on_stream_event(_result('search_files', 'sf1'))
    await rend_clip.finish()
    assert _rows(surf_clip, width=100) == ["● Explored 1 search ('very…) · ctrl+o to expand"]


async def test_exhausted_expanded_budget_preserves_file_identity_and_thinking_previews() -> None:
    surf_id = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    con_id = Console(file=surf_id, force_terminal=True, color_system=None, width=100)
    id_ticks = iter([1.0, 4.0, 5.0, 7.0])
    compact_id = CompactTranscript(
        con_id, render_markdown=render_markdown, max_expanded_chars=4, clock=lambda: next(id_ticks)
    )
    compact_id.add_note('123456')  # Exhausts the 4-char expanded payload budget.
    compact_id.start_thinking('Late start thought')
    compact_id.end_thinking()
    compact_id.start_thinking('')
    compact_id.feed_thinking('Late streamed thought')
    compact_id.end_thinking()
    compact_id.add_tool_call(_call('edit_file', 'e1', path='a/config.py'))
    compact_id.handle_capability(
        FileEditedEvent(
            path='a/config.py', root_dir='/tmp', content_hash='h1', diff='', truncated=False, tool_call_id='e1'
        )
    )
    compact_id.add_tool_result(_result('edit_file', 'e1'))
    compact_id.add_tool_call(_call('edit_file', 'e2', path='b/config.py'))
    compact_id.handle_capability(
        FileEditedEvent(
            path='b/config.py', root_dir='/tmp', content_hash='h2', diff='', truncated=False, tool_call_id='e2'
        )
    )
    compact_id.add_tool_result(_result('edit_file', 'e2'))
    compact_id.close(trailing_blank=True)
    assert _rows(surf_id, width=100) == [
        '○ Thought for 3s (Late start thought)',
        '○ Thought for 2s (Late streamed thought)',
        '● Edited 2 files (a/config.py, b/config.py) · ctrl+o to expand',
    ]
    surf_id.transcript.toggle_details()
    expanded_id = '\n'.join(_rows(surf_id, width=100))
    assert 'edit_file a/config.py' in expanded_id and 'edit_file b/config.py' in expanded_id


async def test_retained_details_charge_transcript_budget_and_invalidate() -> None:
    surf_evict = PromptSurface(output=io.StringIO(), size=lambda: (80, 20), transcript=TranscriptBuffer(max_chars=120))
    con_evict = Console(file=surf_evict, force_terminal=True, color_system=None, width=80)
    compact_evict = CompactTranscript(con_evict, render_markdown=render_markdown, max_expanded_chars=80, max_entries=2)
    for turn in range(4):
        compact_evict.add_note(f'turn-{turn} ' + 'x' * 70)
        compact_evict.add_tool_call(_call('read_file', f't{turn}-a', path=f'first_{turn}.py'))
        compact_evict.add_tool_call(_call('read_file', f't{turn}-b', path=f'recent_{turn}.py'))
        compact_evict.close(trailing_blank=True)
    rows_evict = '\n'.join(_rows(surf_evict, width=80))
    assert 'recent_3.py' in rows_evict
    assert '… 1 earlier action omitted …' in rows_evict
    assert 'first_0.py' not in rows_evict

    # Calling `invalidate()` without `extra_chars` refreshes a block without altering its charged size.
    def _echo(*, source: str, width: int) -> str:
        del width
        return source

    block = surf_evict.markdown(render=_echo, width=80)
    block.extend('ok\n')
    block.invalidate()
    assert block.rows(width=70) == ('ok',)
    assert block.chars == 3


@pytest.mark.parametrize('trailing_spaces', [1, 8, 64])
async def test_provider_suffix_and_trailing_whitespace_trimming(trailing_spaces: int) -> None:
    surf_ws, rend_ws = _live(width=100)
    await rend_ws.on_stream_event(_call('tool' + ' ' * trailing_spaces, 'ws1'))
    await rend_ws.on_stream_event(_result('tool' + ' ' * trailing_spaces, 'ws1'))
    await rend_ws.on_stream_event(_call('search (anthropic)', 'ws2'))
    await rend_ws.on_stream_event(_result('search (anthropic)', 'ws2'))
    await rend_ws.finish()
    assert _rows(surf_ws, width=100) == ['● Called 2 tools (tool, search) · ctrl+o to expand']


async def test_shell_finish_matches_by_call_id_or_pid_without_clobbering() -> None:
    surf_sh = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    con_sh = Console(file=surf_sh, force_terminal=True, color_system=None, width=100)
    compact_sh = CompactTranscript(con_sh, render_markdown=render_markdown, max_entries=1)
    compact_sh.add_tool_call(_call('shell', 'sh-1', command='echo first'))
    compact_sh.handle_capability(CommandStartedEvent(tool_call_id='sh-1', command='echo first', pid=101))
    compact_sh.handle_capability(
        CommandFinishedEvent(
            tool_call_id='sh-1',
            exit_code=0,
            pid=101,
            output_path='/tmp/first.log',
            status_path='/tmp/first.status',
            line_count=1,
            truncated=False,
        )
    )
    # Unknown explicit `tool_call_id` must NOT overwrite `sh-1`.
    compact_sh.handle_capability(
        CommandFinishedEvent(
            tool_call_id='sh-unknown',
            exit_code=9,
            pid=202,
            output_path='/tmp/second.log',
            status_path='/tmp/second.status',
            line_count=1,
            truncated=True,
        )
    )
    # Event without call ID and non-matching PID does not overwrite `sh-1`.
    compact_sh.handle_capability(
        CommandFinishedEvent(
            tool_call_id=None,
            exit_code=7,
            pid=999,
            output_path='/tmp/other.log',
            status_path='/tmp/other.status',
            line_count=1,
            truncated=False,
        )
    )
    compact_sh.close(trailing_blank=True)
    surf_sh.transcript.toggle_details()
    expanded_sh = '\n'.join(_rows(surf_sh, width=100))
    assert 'exit 0' in expanded_sh
    assert 'exit 9' not in expanded_sh
    assert 'exit 7' not in expanded_sh

    # PID match when `tool_call_id` is None finds the right command.
    surf_pid, rend_pid = _live(width=100)
    await rend_pid.on_stream_event(CommandStartedEvent(tool_call_id=None, command='echo one', pid=301))
    await rend_pid.on_stream_event(CommandStartedEvent(tool_call_id=None, command='echo two', pid=302))
    await rend_pid.on_stream_event(
        CommandFinishedEvent(
            tool_call_id=None,
            exit_code=2,
            pid=301,
            output_path='/tmp/301.log',
            status_path='/tmp/301.status',
            line_count=1,
            truncated=False,
        )
    )
    await rend_pid.finish()
    surf_pid.transcript.toggle_details()
    expanded_pid = '\n'.join(_rows(surf_pid, width=100))
    assert 'exit 2' in expanded_pid and 'echo one' in expanded_pid


async def test_evicted_provisional_blocks_release_weakrefs_and_merge_buffered_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    surf_prov, rend_prov = _live(width=100)
    await rend_prov.on_stream_event(PartStartEvent(index=0, part=TextPart('')))
    await rend_prov.on_stream_event(PartEndEvent(index=0, part=TextPart('')))
    block_ref = rend_prov._provisional_texts[-1].block_ref  # pyright: ignore[reportPrivateUsage]
    assert block_ref is not None and block_ref() is not None
    surf_prov.transcript.clear()
    gc.collect()
    assert block_ref() is None
    await rend_prov.finish()
    assert _rows(surf_prov, width=100) == []

    # Streaming >256 consecutive non-live TextParts merges past the staging part cap without losing ordering.
    out_many = io.StringIO()
    rend_many = CompactStreamRenderer(
        Console(file=out_many, width=100, color_system=None),
        stop_loading=lambda: None,
        smooth=False,
    )
    for idx in range(260):
        await rend_many.on_stream_event(PartStartEvent(index=idx, part=TextPart(f'p{idx} ')))
        await rend_many.on_stream_event(PartEndEvent(index=idx, part=TextPart(f'p{idx} ')))
    await rend_many.finish()
    assert 'p0' in out_many.getvalue() and 'p259' in out_many.getvalue()

    # Once the off-surface character budget is exhausted, further deltas are discarded without growing chunks.
    monkeypatch.setattr(compact_renderer, '_MAX_PROVISIONAL_CHARS', 4)
    out_cap = io.StringIO()
    rend_cap = CompactStreamRenderer(
        Console(file=out_cap, width=100, color_system=None),
        stop_loading=lambda: None,
        smooth=False,
    )
    await rend_cap.on_stream_event(PartStartEvent(index=0, part=TextPart('abcd')))
    await rend_cap.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='efgh')))
    await rend_cap.on_stream_event(PartEndEvent(index=0, part=TextPart('abcdefgh')))
    await rend_cap.finish()
    assert out_cap.getvalue() == 'abcd\n\n'


async def test_entry_cap_retains_head_and_tail_with_omission_notice() -> None:
    surf_cap = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    con_cap = Console(file=surf_cap, force_terminal=True, color_system=None, width=100)
    compact_cap = CompactTranscript(con_cap, render_markdown=render_markdown, max_entries=5)
    for idx in range(4):
        compact_cap.add_tool_call(_call('read_file', f'r-{idx}', path=f'f{idx}.py'))
        compact_cap.add_tool_result(_result('read_file', f'r-{idx}', outcome='failed' if idx == 3 else 'success'))
    # Index 4 is a `tool_call_id=None` shell entry; two later calls evict index 3 (failed read) then index 4 (anon).
    compact_cap.handle_capability(CommandStartedEvent(tool_call_id=None, command='echo anon', pid=44))
    compact_cap.add_tool_call(_call('read_file', 'r-4', path='f4.py'))
    compact_cap.add_tool_result(_result('read_file', 'r-4'))
    compact_cap.add_tool_call(_call('edit_file', 'late-edit', path='src/late.py'))
    compact_cap.handle_capability(
        FileEditedEvent(
            path='src/late.py',
            root_dir='/tmp',
            content_hash='hl',
            diff='',
            truncated=False,
            tool_call_id='late-edit',
        )
    )
    compact_cap.add_tool_result(_result('edit_file', 'late-edit'))
    compact_cap.close(trailing_blank=True)
    collapsed_cap = _rows(surf_cap, width=100)
    assert collapsed_cap == [
        '● Explored 4 files (f0.py, f1.py, f2.py, f4.py)',
        '… 2 earlier actions omitted (1 failed) …',
        '● Edited 1 file (late.py) · ctrl+o to expand',
    ]
    surf_cap.transcript.toggle_details()
    expanded_cap = '\n'.join(_rows(surf_cap, width=100))
    assert '… 2 earlier actions omitted (1 failed) …' in expanded_cap
    assert 'edit_file src/late.py' in expanded_cap

    # When > MAX_VISIBLE_ROWS alternating groups overflow `max_entries`, the fold row includes omitted count.
    surf_fold = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    con_fold = Console(file=surf_fold, force_terminal=True, color_system=None, width=100)
    compact_fold = CompactTranscript(con_fold, render_markdown=render_markdown, max_entries=8)
    for idx in range(10):
        if idx % 2 == 0:
            compact_fold.add_tool_call(_call('read_file', f'fr-{idx}', path=f'f{idx}.py'))
            compact_fold.add_tool_result(_result('read_file', f'fr-{idx}'))
        else:
            compact_fold.add_tool_call(_call('shell', f'fs-{idx}', command=f'echo {idx}'))
            compact_fold.handle_capability(
                CommandStartedEvent(tool_call_id=f'fs-{idx}', command=f'echo {idx}', pid=idx)
            )
            compact_fold.add_tool_result(_result('shell', f'fs-{idx}'))
    compact_fold.close(trailing_blank=True)
    assert any('2 omitted' in row for row in _rows(surf_fold, width=100))


async def test_thinking_preview_latches_and_expanded_view_caches_finished_entries() -> None:
    render_calls = 0
    invalidations = 0

    def counting_render(*, source: str, width: int, thinking: bool, colors: ColorSystemName | None) -> str:
        nonlocal render_calls
        render_calls += 1
        return render_markdown(source=source, width=width, thinking=thinking, colors=colors)

    def note_change() -> None:
        nonlocal invalidations
        invalidations += 1

    surf_cache = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    surf_cache.transcript.changed = note_change
    con_cache = Console(file=surf_cache, force_terminal=True, color_system=None, width=100)
    compact_cache = CompactTranscript(con_cache, render_markdown=counting_render, shell_lines=2)
    compact_cache.start_thinking('\n   \n')
    compact_cache.feed_thinking('Line ')
    compact_cache.feed_thinking('one\n')
    changes_after_line_one = invalidations
    compact_cache.feed_thinking('Line two still collapsed')
    assert invalidations == changes_after_line_one
    compact_cache.end_thinking()
    # Long single-line thinking latches its preview once the preview cap is reached.
    compact_cache.start_thinking('a' * 300)
    changes_after_long = invalidations
    compact_cache.feed_thinking('TAIL_AFTER_CAP')
    assert invalidations == changes_after_long
    assert 'TAIL_AFTER_CAP' not in '\n'.join(_rows(surf_cache, width=100))
    compact_cache.end_thinking()
    compact_cache.add_note('Finished note.')
    # Expand mid-turn and stream another thinking block; finished entries hit cache on subsequent frames.
    surf_cache.transcript.toggle_details()
    compact_cache.start_thinking('Second thought')
    _rows(surf_cache, width=100)
    calls_first_frame = render_calls
    compact_cache.feed_thinking(' more')
    _rows(surf_cache, width=100)
    # Only the in-progress thinking entry re-rendered (+1), not the finished thinking steps or note.
    assert render_calls == calls_first_frame + 1
    compact_cache.end_thinking()
    compact_cache.close(trailing_blank=True)


async def test_expanded_shell_output_clips_to_shell_lines() -> None:
    surf = PromptSurface(output=io.StringIO(), size=lambda: (100, 30))
    con = Console(file=surf, force_terminal=True, color_system=None, width=100)
    compact = CompactTranscript(con, render_markdown=render_markdown, shell_lines=2)
    compact.add_tool_call(_call('shell', 'sh-clip', command='seq 1 5'))
    compact.handle_capability(CommandStartedEvent(tool_call_id='sh-clip', command='seq 1 5', pid=55))
    compact.handle_capability(
        CommandFinishedEvent(
            tool_call_id='sh-clip',
            exit_code=0,
            pid=55,
            output_path='/tmp/seq.log',
            status_path='/tmp/seq.status',
            line_count=5,
            truncated=False,
        )
    )
    compact.add_tool_result(_result('shell', 'sh-clip', '1\n2\n3\n4\n5'))
    compact.close(trailing_blank=True)
    surf.transcript.toggle_details()
    expanded_shell = '\n'.join(_rows(surf, width=100))
    assert '1' in expanded_shell and '2' in expanded_shell
    assert '… +3 more lines' in expanded_shell
    assert '\n    5' not in expanded_shell


async def test_many_live_text_parts_preserve_order_and_clear_on_fold() -> None:
    # 1. Finishing after >256 live TextParts preserves all parts in order.
    surf_over, rend_over = _live(width=100)
    for idx in range(258):
        await rend_over.on_stream_event(PartStartEvent(index=idx, part=TextPart(f'part-{idx}')))
        await rend_over.on_stream_event(PartEndEvent(index=idx, part=TextPart(f'part-{idx}')))
    await rend_over.finish()
    over_text = surf_over.transcript.printed(width=100)
    assert 'part-0' in over_text and 'part-256' in over_text and 'part-257' in over_text

    # 2. A tool call after >256 live TextParts clears every earlier live block so none leak above the summary.
    surf_fold, rend_fold = _live(width=100)
    for idx in range(258):
        await rend_fold.on_stream_event(PartStartEvent(index=idx, part=TextPart(f'note-{idx}')))
        await rend_fold.on_stream_event(PartEndEvent(index=idx, part=TextPart(f'note-{idx}')))
    await rend_fold.on_stream_event(_call('read_file', 'r-after', path='done.py'))
    await rend_fold.on_stream_event(_result('read_file', 'r-after'))
    await rend_fold.on_stream_event(PartStartEvent(index=300, part=TextPart('Final answer.')))
    await rend_fold.on_stream_event(PartEndEvent(index=300, part=TextPart('Final answer.')))
    await rend_fold.finish()
    assert _rows(surf_fold, width=100) == [
        '● Explored 1 file (done.py) · ctrl+o to expand',
        '',
        'Final answer.',
    ]


async def test_non_tty_monochrome_failure_and_reused_tool_call_ids() -> None:
    # 1. Non-TTY monochrome output includes `· 1 failed` in text when a tool fails.
    mono_out = io.StringIO()
    mono_rend = CompactStreamRenderer(
        Console(file=mono_out, width=100, color_system=None),
        stop_loading=lambda: None,
        smooth=False,
    )
    await mono_rend.on_stream_event(_call('write_file', 'w1', path='out.txt'))
    await mono_rend.on_stream_event(
        FileChangeRequestedEvent(
            path='out.txt', root_dir='/tmp', operation='write', diff='+x', truncated=False, tool_call_id='w1'
        )
    )
    await mono_rend.on_stream_event(_result('write_file', 'w1', 'permission denied', outcome='failed'))
    await mono_rend.finish()
    assert '● Wrote 1 file · 1 failed (out.txt)' in mono_out.getvalue()

    # 2. Reusing an earlier wrapped `run_code` tool_call_id for a later refused `write_file` does not swallow refusal.
    surf_reuse, rend_reuse = _live(width=100)
    await rend_reuse.on_stream_event(_call('run_code', 'shared-id', code='await read_file(path="a.py")'))
    await rend_reuse.on_stream_event(
        SandboxCallStartedEvent(call=ToolCallPart('read_file', {'path': 'a.py'}, tool_call_id='shared-id__0'))
    )
    await rend_reuse.on_stream_event(
        SandboxCallFinishedEvent(result=ToolReturnPart('read_file', 'ok', tool_call_id='shared-id__0'))
    )
    await rend_reuse.on_stream_event(_result('run_code', 'shared-id'))
    await rend_reuse.on_stream_event(_call('write_file', 'shared-id', path='out.py'))
    await rend_reuse.on_stream_event(
        FileChangeRequestedEvent(
            path='out.py',
            root_dir='/tmp',
            operation='write',
            diff='+bad',
            truncated=False,
            cancelled=True,
            cancel_reason='user declined',
            tool_call_id='shared-id',
        )
    )
    await rend_reuse.on_stream_event(_result('write_file', 'shared-id'))
    await rend_reuse.finish()
    assert _rows(surf_reuse, width=100) == [
        '● Explored 1 file (a.py)',
        '● Wrote 1 file · 1 failed (out.py) · ctrl+o to expand',
    ]

    # 3. A later eager `run_code` reusing a completed file write's ID never erases the completed write or its diff.
    surf_keep, rend_keep = _live(width=100)
    await rend_keep.on_stream_event(_call('write_file', 'reuse-write', path='kept.py'))
    await rend_keep.on_stream_event(
        FileChangeRequestedEvent(
            path='kept.py',
            root_dir='/tmp',
            operation='write',
            diff='+kept_line',
            truncated=False,
            tool_call_id='reuse-write',
        )
    )
    await rend_keep.on_stream_event(
        FileWrittenEvent(path='kept.py', root_dir='/tmp', content_hash='hk', tool_call_id='reuse-write')
    )
    await rend_keep.on_stream_event(_result('write_file', 'reuse-write'))
    await rend_keep.on_stream_event(
        SandboxCallStartedEvent(call=ToolCallPart('read_file', {'path': 'b.py'}, tool_call_id='reuse-write__0'))
    )
    await rend_keep.on_stream_event(
        SandboxCallFinishedEvent(result=ToolReturnPart('read_file', 'ok', tool_call_id='reuse-write__0'))
    )
    await rend_keep.on_stream_event(_call('run_code', 'reuse-write', code='await read_file(path="b.py")'))
    await rend_keep.on_stream_event(_result('run_code', 'reuse-write'))
    await rend_keep.finish()
    assert _rows(surf_keep, width=100) == [
        '● Wrote 1 file (kept.py)',
        '● Explored 1 file (b.py) · ctrl+o to expand',
    ]
    surf_keep.transcript.toggle_details()
    assert '+ kept_line' in '\n'.join(_rows(surf_keep, width=100))


async def test_expanded_diffs_render_again_when_diff_blocks_or_the_background_change() -> None:
    blocks = False
    surf = PromptSurface(output=io.StringIO(), size=lambda: (40, 30))
    con = Console(file=surf, force_terminal=True, color_system='truecolor', width=40)
    compact = CompactTranscript(con, render_markdown=render_markdown)
    compact.add_tool_call(_call('edit_file', 'e1', path='a.py'))
    compact.handle_capability(
        FileEditedEvent(
            path='a.py', root_dir='/tmp', content_hash='h', diff='-old\n+new', truncated=False, tool_call_id='e1'
        )
    )
    compact.add_tool_result(_result('edit_file', 'e1'))
    compact.close(trailing_blank=True)
    surf.transcript.toggle_details()

    def frame() -> tuple[str, ...]:
        return surf.transcript.frame(width=40, height=50).rows

    with theme.use(lambda: 'default', diff_blocks=lambda: blocks):
        lines = frame()
        blocks = True
        assert frame() != lines
        blocks = False
        assert frame() == lines
    with theme.use(lambda: 'default', background='#FFFFFF'):
        assert frame() != lines


async def test_evicting_an_expanded_blocks_rows_releases_its_entries_renders() -> None:
    renders = 0

    def counting_render(*, source: str, width: int, thinking: bool, colors: ColorSystemName | None) -> str:
        nonlocal renders
        renders += 1
        return render_markdown(source=source, width=width, thinking=thinking, colors=colors)

    transcript = TranscriptBuffer(max_lines=5)
    surf = PromptSurface(output=io.StringIO(), size=lambda: (80, 30), transcript=transcript)
    con = Console(file=surf, force_terminal=True, color_system=None, width=80)
    compact = CompactTranscript(con, render_markdown=counting_render)
    compact.add_note('\n\n'.join('abcdefgh'))
    compact.close(trailing_blank=False)
    transcript.toggle_details()
    item = transcript.ids()[0]
    assert len(transcript.rows(item, width=80)) == transcript.max_lines
    before = renders

    other = surf.markdown(render=partial(render_markdown, thinking=False, colors=None), width=80)
    other.write('ok\n')
    assert transcript.rows(transcript.ids()[-2], width=80) == ('ok',)
    transcript.rows(item, width=80)
    assert renders == before + 1


@pytest.mark.parametrize('native', [False, True])
async def test_evicted_tool_entries_release_their_charged_chars(native: bool) -> None:
    surf = PromptSurface(output=io.StringIO(), size=lambda: (80, 30), transcript=TranscriptBuffer(max_chars=1_000))
    con = Console(file=surf, force_terminal=True, color_system=None, width=80)
    con.print('earlier output')
    compact = CompactTranscript(con, render_markdown=render_markdown, max_entries=1)
    for index in range(8):
        compact.add_tool_call(_call('lookup', f'f{index}'))
        result = _result('lookup', f'f{index}', 'boom ' * 40, outcome='success' if native else 'failed')
        compact.add_tool_result(NativeToolResultEvent(result.part) if native else result)
    # Charged for one retained entry, the block leaves the transcript's budget room for earlier output.
    assert 'earlier output' in _rows(surf, width=80)

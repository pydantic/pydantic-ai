"""Tests for `RenderSandbox(desktop=True)`, against the fake Render SDK with a scripted X display."""

from __future__ import annotations

import os
import shlex
from pathlib import Path

import pytest
from inline_snapshot import snapshot

from ...conftest import try_import

with try_import() as imports_successful:
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from pydantic_ai import Agent
    from pydantic_ai.computer_use import ComputerReturnPart
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.workspaces import CommandResult, WorkspaceCommand, WorkspaceUnavailableError
    from pydantic_ai_harness.computer_use import ComputerUse
    from pydantic_ai_harness.render_sandbox import RenderSandbox, RenderSandboxBackend

    from ..computer_use._fake_x_display import FakeDisplay
    from ..computer_use.display_fakes import (
        FAKE_SCREENSHOT,
        full_display,
        look_click_then_finish,
        scripted_computer_model,
    )
    from ..conftest import Instrumented
    from .workspace_helpers import WorkspaceHarness

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='render not installed'),
    pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host'),
]


@pytest.fixture
def display(workspace_harness: WorkspaceHarness) -> FakeDisplay:
    """Answer the display's commands with a scripted X display; every other command runs as before."""
    display = FakeDisplay()
    run = workspace_harness.execute

    async def execute(
        sandbox_id: str, command: WorkspaceCommand, *, working_dir: str, env: dict[str, str]
    ) -> CommandResult:
        line = command if isinstance(command, str) else shlex.join(command)
        if not display.answers(line):
            return await run(sandbox_id, command, working_dir=working_dir, env=env)
        assert env['DISPLAY'] == ':1'
        stdout, stderr, exit_code = display(line, None)
        return CommandResult(exit_code=exit_code, stdout=stdout, stderr=stderr)

    workspace_harness.execute = execute
    return display


async def test_a_shell_command_finds_the_desktop_running(
    workspace_harness: WorkspaceHarness, display: FakeDisplay
) -> None:
    # A program the shell starts opens on the screen, so a command starts the display.
    backend = workspace_harness.backend(desktop=True, env={'FOO': 'bar'})

    result = await backend.run('echo "$DISPLAY $FOO"', shell=True)

    assert result.stdout == ':1 bar\n'
    assert len(display.starts) == 1


async def test_a_desktop_size_sets_the_display_it_starts(
    workspace_harness: WorkspaceHarness, display: FakeDisplay
) -> None:
    await full_display(workspace_harness.backend(desktop=(1440, 900))).display_size()

    (start,) = display.starts
    assert start.endswith(' sh 1440x900')


def test_a_new_desktop_sandbox_needs_internet_access_to_install_the_display_programs() -> None:
    with pytest.raises(UserError, match='needs `allow_internet_access=True`'):
        RenderSandboxBackend(desktop=True, allow_internet_access=False)


async def test_a_desktop_sandbox_reattaches_with_its_display(
    workspace_harness: WorkspaceHarness, display: FakeDisplay
) -> None:
    created = workspace_harness.backend()
    await created.working_dir()
    ref = created.ref
    assert ref is not None
    client, working_dir = workspace_harness.client, str(workspace_harness.root)

    # Attaching installs nothing it can't, so the network setting for new sandboxes doesn't stop it.
    desktop = RenderSandboxBackend(
        client=client, ref=ref, working_dir=working_dir, desktop=(1440, 900), allow_internet_access=False
    )
    await full_display(desktop).display_size()
    # The capability hands its desktop size to the backend it attaches.
    await full_display(
        RenderSandbox(client=client, working_dir=working_dir, desktop=(1440, 900)).backend(ref)
    ).display_size()

    assert [start.endswith(' sh 1440x900') for start in display.starts] == [True, True]
    assert RenderSandbox(client=client, working_dir=working_dir).backend(ref).display is None


async def test_a_desktop_capability_runs_the_computer_tool_on_a_new_sandbox(
    workspace_harness: WorkspaceHarness, display: FakeDisplay, tmp_path: Path
) -> None:
    agent = Agent(
        FunctionModel(look_click_then_finish),
        capabilities=[
            RenderSandbox(client=workspace_harness.client, working_dir=str(tmp_path), desktop=True),
            ComputerUse(native=False),
        ],
    )

    result = await agent.run('Click.')

    looked, clicked = [
        part for message in result.all_messages() for part in message.parts if isinstance(part, ComputerReturnPart)
    ]
    assert looked.result == {'performed': 1}
    assert clicked.result == {'performed': 1}
    assert clicked.screenshot is not None and clicked.screenshot.data == FAKE_SCREENSHOT
    assert workspace_harness.created == ['sb-1']
    (start,) = display.starts
    assert 'apt_get install' in start and 'fluxbox tint2 xterm' in start and 'setsid fluxbox' in start
    assert any(command.endswith('mousemove 3 4 click --repeat 1 1') for command in display.xdotool)


def _display_start_spans(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return [span for span in exporter.get_finished_spans() if span.name == 'computer_use display start']


@pytest.mark.parametrize('native', [True, False], ids=['while-tools-are-prepared', 'in-the-tool-call'])
async def test_computer_use_traces_the_display_start(
    workspace_harness: WorkspaceHarness, display: FakeDisplay, tmp_path: Path, instrumented: Instrumented, native: bool
) -> None:
    instrumentation, exporter = instrumented(False)
    sandbox = RenderSandbox(client=workspace_harness.client, working_dir=str(tmp_path), desktop=True)
    agent = Agent(
        scripted_computer_model([{'type': 'screenshot'}], [{'type': 'screenshot'}]),
        capabilities=[sandbox, ComputerUse(native=native), instrumentation],
    )

    await agent.run('Look.')

    assert len(display.starts) == 1
    (span,) = _display_start_spans(exporter)
    assert dict(span.attributes or {}) == snapshot(
        {
            'pydantic_ai.capability.id': 'computer_use',
            'pydantic_ai.capability.namespace': 'computer_use',
            'pydantic_ai.computer_use.display_restarted': False,
        }
    )
    assert span.status.status_code.name == 'UNSET'


async def test_computer_use_traces_a_restart_during_a_call(
    workspace_harness: WorkspaceHarness, display: FakeDisplay, tmp_path: Path, instrumented: Instrumented
) -> None:
    # The X server stops under the click, so the call restarts the display for its closing screenshot.
    display.stops_under_input = 1
    display.marks_restarts = True
    instrumentation, exporter = instrumented(False)
    sandbox = RenderSandbox(client=workspace_harness.client, working_dir=str(tmp_path), desktop=True)
    agent = Agent(
        scripted_computer_model([{'type': 'screenshot'}], [{'type': 'click', 'x': 1, 'y': 1}]),
        capabilities=[sandbox, ComputerUse(settle_seconds=0), instrumentation],
    )

    await agent.run('Click.')

    assert [
        (span.attributes or {}).get('pydantic_ai.computer_use.display_restarted')
        for span in _display_start_spans(exporter)
    ] == [False, True]


async def test_computer_use_traces_a_restart_to_release_a_button_at_run_end(
    workspace_harness: WorkspaceHarness, display: FakeDisplay, tmp_path: Path, instrumented: Instrumented
) -> None:
    calls = [[{'type': 'mouse_down'}], [{'type': 'click', 'x': 1, 'y': 1}]]

    def press_then_lose_the_display(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not calls:
            return ModelResponse(parts=[TextPart('done')])
        if len(calls) == 1:
            # The X server stops under the click and again under the call's release, so the button may still be held.
            display.stops_under_input = 2
        return ModelResponse(parts=[ToolCallPart('computer', {'actions': calls.pop(0)})])

    display.marks_restarts = True
    instrumentation, exporter = instrumented(False)
    sandbox = RenderSandbox(client=workspace_harness.client, working_dir=str(tmp_path), desktop=True)
    agent = Agent(
        FunctionModel(press_then_lose_the_display),
        capabilities=[sandbox, ComputerUse(native=False, settle_seconds=0), instrumentation],
    )

    await agent.run('Drag.')

    # The first start, the call's restart to release the button, and the run end's restart to release it again.
    assert [
        (span.attributes or {}).get('pydantic_ai.computer_use.display_restarted')
        for span in _display_start_spans(exporter)
    ] == [False, True, True]
    assert display.xdotool[-1].endswith('mouseup 1')


async def test_computer_use_marks_a_failed_display_start(
    workspace_harness: WorkspaceHarness, display: FakeDisplay, tmp_path: Path, instrumented: Instrumented
) -> None:
    display.start_result = ('', 'apt-get: not found', 127)
    instrumentation, exporter = instrumented(False)
    sandbox = RenderSandbox(client=workspace_harness.client, working_dir=str(tmp_path), desktop=True)
    agent = Agent(
        scripted_computer_model([{'type': 'screenshot'}]), capabilities=[sandbox, ComputerUse(), instrumentation]
    )

    with pytest.raises(WorkspaceUnavailableError):
        await agent.run('Look.')

    assert [
        (span.status.status_code.name, (span.attributes or {}).get('error.type'))
        for span in _display_start_spans(exporter)
    ] == snapshot([('ERROR', 'pydantic_ai.workspaces.protocol.WorkspaceUnavailableError')])

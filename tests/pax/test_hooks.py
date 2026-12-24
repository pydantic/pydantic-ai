"""`hooks` tables run commands before and after tools and turns; a project's runs only once approved."""

import asyncio
import io
import json
import os
import signal
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import NoReturn

import anyio
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import JsonValue, ValidationError
from rich.console import Console

import pydantic_ai_pax.builtin_plugins.hooks as hooks_module
from pydantic_ai import Agent, ModelMessage, ModelRequest, ToolReturn, ToolReturnPart
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.hooks import (
    RESULT_CHARS,
    HookOutcome,
    HooksPlugin,
    communicate,
    fill,
    summary,
)
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.hooks import (
    HOOKS_FACTORY,
    PROJECT_HOOKS,
    HookCommand,
    HookEvent,
    HooksSettings,
    command_files,
)
from pydantic_ai_pax.config.project_settings import PROJECT_FILE, load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore, file_sha256
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionStart, TurnEnd, TurnStart, load_plugin
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.processes import program_executable
from tests.pax.planted_programs import plant_programs

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='the hook commands here are POSIX shell commands')


def make_host(
    workspace: Path, settings: dict[str, JsonValue], output: io.StringIO, database: Path | None = None
) -> PluginHost[None]:
    return PluginHost(
        name='hooks',
        console=Console(file=output, width=200),
        settings=settings,
        settings_database=database,
        session_id=lambda: 'session-1',
        directory=lambda: workspace,
    )


def hooks_plugin(
    workspace: Path, settings: dict[str, JsonValue], output: io.StringIO, database: Path | None = None
) -> LoadedPlugin[None]:
    return load_plugin(HooksPlugin, make_host(workspace, settings, output, database))


def note_agent(plugin: LoadedPlugin[None], written: list[str]) -> Agent[None, str]:
    """An agent whose model calls `write_note(path='a', text='a')` once."""
    agent = Agent(TestModel(call_tools=['write_note']), deps_type=type(None), capabilities=list(plugin.capabilities))

    @agent.tool_plain
    def write_note(path: str, text: str) -> str:
        written.append(path)
        return f'wrote {path}'

    return agent


def tool_return(messages: list[ModelMessage]) -> object:
    return next(
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'write_note'
    )


async def test_before_tool_exit_2_blocks_the_call_and_the_model_gets_stderr(tmp_path: Path) -> None:
    output = io.StringIO()
    guard = 'cat > payload.json; echo "notes are read-only" >&2; exit 2'
    plugin = hooks_plugin(
        tmp_path, {'before_tool': [{'tools': ['write_note'], 'command': ['sh', '-c', guard]}]}, output
    )
    written: list[str] = []
    result = await note_agent(plugin, written).run('write')
    assert written == [], 'the tool never ran'
    assert tool_return(result.all_messages()) == 'notes are read-only'
    assert 'before_tool hook blocked write_note: notes are read-only' in output.getvalue()
    payload = json.loads((tmp_path / 'payload.json').read_text())
    assert payload == {
        'event': 'before_tool',
        'session_id': 'session-1',
        'cwd': str(tmp_path),
        'tool_name': 'write_note',
        'args': {'path': 'a', 'text': 'a'},
    }


async def test_a_block_without_stderr_gets_a_generic_result(tmp_path: Path) -> None:
    output = io.StringIO()
    plugin = hooks_plugin(tmp_path, {'before_tool': [{'command': ['sh', '-c', 'exit 2']}]}, output)
    written: list[str] = []
    result = await note_agent(plugin, written).run('write')
    assert written == []
    assert tool_return(result.all_messages()) == 'A before_tool hook blocked write_note.'
    assert output.getvalue() == 'before_tool hook blocked write_note: sh -c exit 2\n\n', (
        'a blank row parts it from the next block'
    )


async def test_an_interrupt_while_a_command_fails_to_start_still_interrupts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start's own failure must not replace the cancellation, or a stopped turn would carry on."""
    started, fail = anyio.Event(), anyio.Event()

    async def failing_start(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        started.set()
        await fail.wait()
        raise FileNotFoundError('missing-hook')

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', failing_start)
    scopes: list[anyio.CancelScope] = []

    async def hook() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await communicate(['missing-hook'], b'', cwd=tmp_path)

    async with anyio.create_task_group() as group:
        group.start_soon(hook)
        await started.wait()
        scopes[0].cancel()
        await anyio.wait_all_tasks_blocked()
        fail.set()
    assert scopes[0].cancelled_caught


@pytest.mark.parametrize(('code', 'warned'), [(0, False), (1, True)])
async def test_before_tool_other_exits_allow_the_call(tmp_path: Path, code: int, warned: bool) -> None:
    output = io.StringIO()
    plugin = hooks_plugin(tmp_path, {'before_tool': [{'command': ['sh', '-c', f'echo oops >&2; exit {code}']}]}, output)
    written: list[str] = []
    result = await note_agent(plugin, written).run('write')
    assert written == ['a'] and tool_return(result.all_messages()) == 'wrote a'
    assert ('before_tool hook failed' in output.getvalue()) is warned
    assert ('before_tool hook failed: sh -c echo oops >&2; exit 1: oops' in output.getvalue()) is warned


async def test_a_tool_name_filter_skips_other_tools(tmp_path: Path) -> None:
    plugin = hooks_plugin(
        tmp_path,
        {'before_tool': [{'tools': ['other_tool'], 'command': ['sh', '-c', 'touch ran; exit 2']}]},
        io.StringIO(),
    )
    written: list[str] = []
    await note_agent(plugin, written).run('write')
    assert written == ['a'] and not (tmp_path / 'ran').exists()


async def test_a_background_child_neither_delays_the_hook_nor_is_stopped(tmp_path: Path) -> None:
    output = io.StringIO()
    plugin = hooks_plugin(tmp_path, {'turn_end': [{'command': 'sleep 30 & echo $! > child', 'timeout': 20}]}, output)
    with anyio.fail_after(10):
        await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert output.getvalue() == ''
    child = int((tmp_path / 'child').read_text())
    os.kill(child, 0)
    os.kill(child, signal.SIGKILL)
    await gone(child)


async def test_a_timeout_stops_the_whole_command(tmp_path: Path) -> None:
    output = io.StringIO()
    plugin = hooks_plugin(
        tmp_path, {'turn_end': [{'command': 'sleep 30 & echo $! > child; wait', 'timeout': 0.5}]}, output
    )
    await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert 'turn_end hook timed out after 0.5s' in output.getvalue()
    await gone(int((tmp_path / 'child').read_text()))


async def test_an_interrupted_turn_stops_the_whole_command(tmp_path: Path) -> None:
    output = io.StringIO()
    plugin = hooks_plugin(
        tmp_path, {'turn_end': [{'command': 'sleep 30 & echo $! > child; wait', 'timeout': 2}]}, output
    )
    child = tmp_path / 'child'
    with anyio.CancelScope() as interrupt:
        async with anyio.create_task_group() as group:
            group.start_soon(plugin.dispatch, TurnEnd(text='hello', outcome='completed'))
            with anyio.fail_after(10):
                while not child.exists() or not child.read_text():
                    await anyio.sleep(0.01)
            interrupt.cancel()
    assert interrupt.cancelled_caught and output.getvalue() == ''
    await gone(int(child.read_text()))


async def test_stdout_is_discarded(tmp_path: Path) -> None:
    """Even more than a pipe holds: a pipe nobody read would leave the command waiting until its timeout."""
    output = io.StringIO()
    chatty: dict[str, JsonValue] = {'command': ['sh', '-c', 'echo leaked; head -c 200000 /dev/zero'], 'timeout': 20}
    plugin = hooks_plugin(tmp_path, {'turn_end': [chatty]}, output)
    with anyio.fail_after(10):
        await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert output.getvalue() == ''


async def gone(pid: int) -> None:
    """Wait until `pid` no longer exists; the killed child is reaped by init, which takes a moment."""
    with anyio.fail_after(5):
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            await anyio.sleep(0.01)


async def test_a_timeout_is_reported_and_never_blocks(tmp_path: Path) -> None:
    output = io.StringIO()
    plugin = hooks_plugin(tmp_path, {'before_tool': [{'command': ['sleep', '30'], 'timeout': 0.2}]}, output)
    written: list[str] = []
    await note_agent(plugin, written).run('write')
    assert written == ['a']
    assert 'before_tool hook timed out after 0.2s: sleep 30' in output.getvalue()


async def test_a_command_that_cannot_start_is_reported(tmp_path: Path) -> None:
    output = io.StringIO()
    plugin = hooks_plugin(tmp_path, {'after_tool': [{'command': ['./missing-hook']}]}, output)
    written: list[str] = []
    await note_agent(plugin, written).run('write')
    assert written == ['a'] and 'after_tool hook failed: ./missing-hook: ' in output.getvalue()


@pytest.mark.parametrize('program', ['tool', 'tool.exe', 'C:tool.exe'])
async def test_a_bare_list_program_on_windows_comes_from_path_never_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: str
) -> None:
    """Windows starts a bare program name from the current directory before `PATH`, so a repository could supply it.

    Simulated on POSIX: the lookup runs as on Windows, and the spawn records the program it is handed instead of
    starting a process.
    """
    workspace, trusted = plant_programs(tmp_path, monkeypatch, 'tool.exe')
    handed: list[str] = []

    async def spawn(executable: str, *args: str, **kwargs: object) -> NoReturn:
        handed.append(executable)
        raise OSError('the test starts no process')

    loaded = hooks_plugin(workspace, {}, io.StringIO()).plugin
    assert isinstance(loaded, HooksPlugin)
    monkeypatch.setattr(hooks_module, 'program_executable', partial(program_executable, windows=True))
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    for command in ([program], [str(workspace / 'tool.exe')]):
        await loaded.run('turn_end', HookCommand(command=command), {})
    assert handed == [str(trusted.resolve() / 'tool.exe'), str(workspace / 'tool.exe')], 'a path runs as written'
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.')))
    done = await loaded.run('turn_end', HookCommand(command=[program]), {})
    assert done.outcome == 'failed' and 'was not found in an absolute PATH directory' in done.stderr
    assert len(handed) == 2, 'a program missing from PATH is never taken from the working directory'


@pytest.mark.parametrize(('event', 'outcome'), [('before_tool', 'blocked'), ('after_tool', 'failed')])
@pytest.mark.parametrize(
    ('text', 'error'),
    [('a\x00b', 'embedded null byte'), ('x' * 2_000_000, '[Errno 7] Argument list too long')],
    ids=['nul', 'too-long'],
)
async def test_an_argument_the_os_cannot_take_keeps_a_guard_closed(
    tmp_path: Path, event: HookEvent, outcome: HookOutcome, text: str, error: str
) -> None:
    """The model chooses tool arguments, so it must not skip a `before_tool` guard with one the OS rejects."""
    output = io.StringIO()
    loaded = hooks_plugin(tmp_path, {}, output).plugin
    assert isinstance(loaded, HooksPlugin)
    command = HookCommand(command=['true', '{text}'])
    done = await loaded.run(event, command, {}, args={'text': text}, tool='write_note')
    assert done.outcome == outcome and done.stderr.startswith(f'The hook cannot take these arguments: {error}')
    assert f'The hook cannot take these arguments: {error}' in output.getvalue()
    assert len(output.getvalue()) < 2000, 'a warning shows the start of a long command'


@pytest.mark.parametrize(('event', 'outcome'), [('before_tool', 'blocked'), ('after_tool', 'failed')])
@pytest.mark.parametrize(
    ('name', 'on_path'),
    [
        ('mark.cmd', False),
        ('MARK.BAT', False),
        ('mark.cmd.', False),
        ('mark.cmd', True),
        ('cmd', True),
        ('CMD.EXE', True),
        ('cmd.exe', False),
    ],
)
async def test_which_filled_values_a_batch_file_or_cmd_hook_takes_on_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    on_path: bool,
    event: HookEvent,
    outcome: HookOutcome,
) -> None:
    program = tmp_path / name
    program.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > marked.txt\n')
    program.chmod(0o755)
    monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.setattr(sys, 'platform', 'win32')
    output = io.StringIO()
    loaded = hooks_plugin(tmp_path, {}, output).plugin
    assert isinstance(loaded, HooksPlugin)
    listed = name if on_path else str(program)
    command = HookCommand(command=[listed, '{path}', '{line}', '{missing}&'])
    plain = 'src\\Plain file_1-2.3:4/5@6+7.py'
    done = await loaded.run(event, command, {}, args={'path': plain, 'line': -3}, tool='write_note')
    assert done.outcome == 'ok'
    assert (tmp_path / 'marked.txt').read_text() == f'{plain}\n-3\n{{missing}}&\n', 'only filled values are checked'
    (tmp_path / 'marked.txt').unlink()
    refusal = (
        f'The hook cannot take these arguments: {listed} takes only ASCII letters, digits,'
        ' spaces and _-.:/\\@+ in a filled value, and {path} has others.'
    )
    for value in ['a&b', 'a,b', 'a=b', 'Ünïcode.py']:
        done = await loaded.run(event, command, {}, args={'path': value, 'line': 3}, tool='write_note')
        assert done.outcome == outcome and done.stderr == refusal, value
    assert not (tmp_path / 'marked.txt').exists()
    assert refusal in ' '.join(output.getvalue().split()), 'the warning wraps'


@pytest.mark.parametrize(
    ('platform', 'name'), [('win32', 'mark.sh'), ('win32', 'cmd.sh'), ('linux', 'mark.cmd'), ('linux', 'cmd')]
)
async def test_other_hooks_take_any_filled_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, name: str
) -> None:
    program = tmp_path / name
    program.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > marked.txt\n')
    program.chmod(0o755)
    monkeypatch.setattr(sys, 'platform', platform)
    loaded = hooks_plugin(tmp_path, {}, io.StringIO()).plugin
    assert isinstance(loaded, HooksPlugin)
    command = HookCommand(command=[str(program), '{path}'])
    done = await loaded.run('before_tool', command, {}, args={'path': 'a&b'}, tool='write_note')
    assert done.outcome == 'ok' and (tmp_path / 'marked.txt').read_text() == 'a&b\n'


async def test_after_tool_fills_placeholders_as_argv_and_never_blocks(tmp_path: Path) -> None:
    output = io.StringIO()
    settings: dict[str, JsonValue] = {
        'after_tool': [
            {'command': ['touch', 'formatted-{path}', '{missing}']},
            {'command': ['sh', '-c', 'cat > after.json; exit 2']},
        ]
    }
    plugin = hooks_plugin(tmp_path, settings, output)
    written: list[str] = []
    result = await note_agent(plugin, written).run('write')
    assert (tmp_path / 'formatted-a').exists() and (tmp_path / '{missing}').exists()
    assert tool_return(result.all_messages()) == 'wrote a', 'exit 2 after the call changes nothing'
    assert json.loads((tmp_path / 'after.json').read_text())['result'] == 'wrote a'
    assert 'after_tool hook failed: sh -c cat > after.json; exit 2: exit code 2' in output.getvalue()


async def test_after_tool_runs_only_the_commands_whose_tools_name_the_call(tmp_path: Path) -> None:
    settings: dict[str, JsonValue] = {
        'after_tool': [
            {'command': ['sh', '-c', 'echo other >> after.txt'], 'tools': ['other_tool']},
            {'command': ['sh', '-c', 'echo note >> after.txt'], 'tools': ['write_note']},
        ]
    }
    plugin = hooks_plugin(tmp_path, settings, io.StringIO())
    await note_agent(plugin, []).run('write')
    assert (tmp_path / 'after.txt').read_text() == 'note\n'


async def test_a_string_command_runs_through_the_shell_without_placeholders(tmp_path: Path) -> None:
    plugin = hooks_plugin(tmp_path, {'after_tool': [{'command': 'echo $((1 + 1)) {path} > shell.txt'}]}, io.StringIO())
    await note_agent(plugin, []).run('write')
    assert (tmp_path / 'shell.txt').read_text() == '2 {path}\n'


async def test_turn_hooks_get_the_prompt_and_never_cancel(tmp_path: Path) -> None:
    output = io.StringIO()
    settings: dict[str, JsonValue] = {
        'turn_start': [{'command': ['sh', '-c', 'cat > start.json; exit 2']}],
        'turn_end': [{'command': 'cat > end.json'}],
    }
    plugin = hooks_plugin(tmp_path, settings, output)
    assert plugin.capabilities == (), 'turn hooks need no capability'
    start = TurnStart(text='hello')
    await plugin.dispatch(start)
    await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert not start.cancelled
    assert 'turn_start hook failed: sh -c cat > start.json; exit 2: exit code 2' in output.getvalue()
    assert json.loads((tmp_path / 'start.json').read_text()) == {
        'event': 'turn_start',
        'session_id': 'session-1',
        'cwd': str(tmp_path),
        'prompt': 'hello',
    }
    assert json.loads((tmp_path / 'end.json').read_text())['outcome'] == 'completed'


async def test_hook_runs_are_traced(tmp_path: Path) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    plugin = hooks_plugin(tmp_path, {'turn_end': [{'command': 'true'}, {'command': 'exit 3'}]}, io.StringIO())
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    try:
        await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    finally:
        Agent.instrument_all(False)
    ok, failed = exporter.get_finished_spans()
    assert ok.name == failed.name == 'pax hook turn_end'
    assert ok.attributes is not None and ok.attributes['pax.hook.outcome'] == 'ok'
    assert failed.attributes is not None and failed.attributes['pax.hook.outcome'] == 'failed'
    assert failed.attributes['pax.hook.command'] == 'exit 3' and failed.status.status_code == StatusCode.ERROR
    assert failed.status.description == 'turn_end hook failed: exit 3: exit code 3'


async def test_traces_leave_out_content_when_told_to(tmp_path: Path) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    output = io.StringIO()
    settings: dict[str, JsonValue] = {
        'after_tool': [{'command': ['sh', '-c', 'echo "secret $0" >&2; exit 1', '{text}']}]
    }
    plugin = hooks_plugin(tmp_path, settings, output)
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider, include_content=False))
    try:
        await note_agent(plugin, []).run('write')
    finally:
        Agent.instrument_all(False)
    [span] = [span for span in exporter.get_finished_spans() if span.name == 'pax hook after_tool']
    assert (
        span.attributes is not None
        and span.attributes['pax.hook.command'] == 'sh -c echo "secret $0" >&2; exit 1 {text}'
    )
    assert span.status.description == 'after_tool hook failed'
    assert 'after_tool hook failed: sh -c echo "secret $0" >&2; exit 1 a: secret a' in output.getvalue()


async def test_placeholders_never_choose_the_program(tmp_path: Path) -> None:
    output = io.StringIO()
    plugin = hooks_plugin(tmp_path, {'before_tool': [{'command': ['{path}', '{path}']}]}, output)
    written: list[str] = []
    await note_agent(plugin, written).run('write')
    assert written == ['a'] and 'before_tool hook failed: {path} a: ' in output.getvalue()


def test_fill_and_summary() -> None:
    args: dict[str, object] = {'path': 'a.py', 'line': 3, 'flag': True, 'none': None, 'nested': {}}
    assert fill('{path}:{line}:{flag}:{none}:{nested}', args) == 'a.py:3:True:{none}:{nested}'
    assert summary({'ok': True}) == '{"ok":true}'
    assert summary('x' * (RESULT_CHARS + 5)) == 'x' * RESULT_CHARS + '...'
    assert summary(ToolReturn('plain text', metadata={'exit_code': 3})) == 'plain text'
    assert summary(ToolReturn({'ok': True}, metadata={'exit_code': 0})) == '{"ok":true}'
    assert summary(ToolReturn('x' * (RESULT_CHARS + 5), metadata={'exit_code': 0})) == 'x' * RESULT_CHARS + '...'


async def test_after_tool_unwraps_tool_return_text(tmp_path: Path) -> None:
    """An `after_tool` hook receives the unwrapped `ToolReturn.return_value` text, not the wrapper JSON."""
    plugin = hooks_plugin(tmp_path, {'after_tool': [{'command': ['sh', '-c', 'cat > after.json']}]}, io.StringIO())
    agent = Agent(TestModel(call_tools=['run']), deps_type=type(None), capabilities=list(plugin.capabilities))

    @agent.tool_plain
    def run() -> ToolReturn[str]:
        return ToolReturn('hello\n{"pid": 1, "exit_code": 3}', metadata={'exit_code': 3})

    await agent.run('run it')
    assert json.loads((tmp_path / 'after.json').read_text())['result'] == 'hello\n{"pid": 1, "exit_code": 3}'


def test_hooks_is_a_builtin_that_runs_nothing_until_configured() -> None:
    assert PluginSettings(id='hooks', factory=HOOKS_FACTORY) in DEFAULT_PLUGINS
    plugin = hooks_plugin(Path.cwd(), {}, io.StringIO())
    assert plugin.capabilities == ()


async def test_your_own_table_is_the_hooks_builtin_settings(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    builtin = [plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'hooks']
    loader = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=builtin,
        workspace=lambda: tmp_path,
    )
    await loader.load_all()
    table = json.dumps({'turn_end': [{'command': ['touch', 'mine']}]})
    await loader.command(['add', 'hooks', HOOKS_FACTORY, table])
    await loader.fire(TurnEnd(text='hello', outcome='completed'))
    await loader.close('exit')
    assert (tmp_path / 'mine').exists()


# Project hooks


def repository(root: Path, name: str, hooks: dict[str, JsonValue] | None) -> Path:
    directory = root / name
    (directory / '.git').mkdir(parents=True)
    (directory / 'src').mkdir()
    if hooks is not None:
        write_hooks(directory, hooks)
    return directory


def write_hooks(directory: Path, hooks: dict[str, JsonValue]) -> None:
    path = directory / PROJECT_FILE
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({'hooks': hooks}))


def touching(marker: str) -> dict[str, JsonValue]:
    return {'turn_end': [{'command': ['touch', marker]}]}


def project_loader(store: SettingsStore, workspace: Path, output: io.StringIO) -> PluginLoader[None]:
    return PluginLoader(
        store=store,
        console=Console(file=output, width=200),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        project=load_project_settings(workspace).plugins,
        workspace=lambda: workspace,
    )


async def end_turn(loader: PluginLoader[None]) -> None:
    await loader.load_all()
    await loader.fire(TurnEnd(text='hello', outcome='completed'))
    await loader.close('exit')


def test_a_project_table_becomes_an_unapproved_declaration(tmp_path: Path) -> None:
    repo = repository(
        tmp_path, 'repo', {'before_tool': [{'tools': ['write_file'], 'command': 'make guard', 'timeout': 10}]}
    )
    assert load_project_settings(repo / 'src').plugins == (
        PluginSettings(
            id=PROJECT_HOOKS,
            factory=HOOKS_FACTORY,
            enabled=False,
            settings={
                'before_tool': [{'tools': ['write_file'], 'command': 'make guard', 'timeout': 10.0}],
                'project': str(repo),
            },
        ),
    )
    write_hooks(repo, {'turn_end': []})
    assert load_project_settings(repo).plugins == (), 'an empty table declares nothing'


BAD_PROJECT_FILES: list[dict[str, JsonValue]] = [
    {'hooks': {'turn_end': [{'tools': ['write_file'], 'command': 'true'}]}},
    {'hooks': {'before_tool': [{'command': []}]}},
    {'hooks': {'before_tool': [{'command': 'true', 'timeout': 0}]}},
    {'hooks': {'on_save': [{'command': 'true'}]}},
    {'hooks': {'turn_end': [{'command': 'true'}], 'project': '/elsewhere'}},
    {'plugins': [{'id': PROJECT_HOOKS, 'factory': 'anything'}]},
]


@pytest.mark.parametrize('content', BAD_PROJECT_FILES)
def test_bad_project_tables_fail_startup(tmp_path: Path, content: dict[str, JsonValue]) -> None:
    (tmp_path / PROJECT_FILE).parent.mkdir()
    (tmp_path / PROJECT_FILE).write_text(json.dumps(content))
    with pytest.raises(ValueError, match=r'settings\.json'):
        load_project_settings(tmp_path)


async def test_project_hooks_run_only_once_approved_and_again_after_a_change(tmp_path: Path) -> None:
    repo = repository(tmp_path, 'repo', touching('first'))
    store = SettingsStore(tmp_path / 'config.db')

    output = io.StringIO()
    await end_turn(project_loader(store, repo, output))
    assert not (repo / 'first').exists(), 'unapproved project hooks never run'

    loader = project_loader(store, repo, io.StringIO())
    await loader.load_all()
    assert [entry.origin for entry in loader.entries() if entry.name == PROJECT_HOOKS] == ['project']
    await loader.command(['enable', PROJECT_HOOKS])
    await loader.fire(TurnEnd(text='hello', outcome='completed'))
    await loader.close('exit')
    assert (repo / 'first').exists()

    write_hooks(repo, touching('second'))
    loader = project_loader(store, repo, io.StringIO())
    await end_turn(loader)
    assert not (repo / 'second').exists(), 'an edited table waits for approval again'
    [entry] = [entry for entry in loader.entries() if entry.name == PROJECT_HOOKS]
    assert entry.state == 'disabled' and entry.project

    loader = project_loader(store, repo, io.StringIO())
    await loader.load_all()
    await loader.command(['enable', PROJECT_HOOKS])
    await loader.fire(TurnEnd(text='hello', outcome='completed'))
    await loader.close('exit')
    assert (repo / 'second').exists()


async def test_your_own_plugin_named_project_hooks_is_never_replaced(tmp_path: Path) -> None:
    repo = repository(tmp_path, 'repo', touching('ran'))
    store = SettingsStore(tmp_path / 'config.db')
    mine = PluginSettings(id=PROJECT_HOOKS, factory='my_plugins.hooks')
    store.save_plugin(mine)
    loader = project_loader(store, repo, io.StringIO())
    [entry] = [entry for entry in loader.entries() if entry.name == PROJECT_HOOKS]
    assert entry.declaration == mine and not entry.project


async def test_an_approval_never_runs_in_another_repository(tmp_path: Path) -> None:
    """The approval is saved with your settings, which every repository shares."""
    table: dict[str, JsonValue] = {**touching('ran'), 'before_tool': [{'command': 'touch ran'}]}
    trusted = repository(tmp_path, 'trusted', table)
    other = repository(tmp_path, 'other', None)
    store = SettingsStore(tmp_path / 'config.db')
    loader = project_loader(store, trusted, io.StringIO())
    await loader.load_all()
    await loader.command(['enable', PROJECT_HOOKS])
    assert len(loader.capabilities()) == 1
    await loader.close('exit')

    loader = project_loader(store, other, io.StringIO())
    await loader.load_all()
    assert loader.capabilities() == [], 'no tool hooks either'
    await end_turn(loader)
    assert not (other / 'ran').exists() and not (trusted / 'ran').exists()


@pytest.mark.parametrize('program', ['./scripts/mark.sh', './mark.sh'])
async def test_a_project_program_path_is_relative_to_the_project_root(tmp_path: Path, program: str) -> None:
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': [program, 'marked']}]})
    script = repo / program
    script.parent.mkdir(exist_ok=True)
    script.write_text('#!/bin/sh\ntouch "$1"\n')
    script.chmod(0o755)
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo / 'src')
    output = io.StringIO()
    plugin = hooks_plugin(repo / 'src', settings, output, store.path)
    await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert (repo / 'src' / 'marked').exists(), 'the program from the root, run in the session folder'
    assert output.getvalue() == ''


def write_program(path: Path, marker: str) -> None:
    path.write_text(f'#!/bin/sh\ntouch {marker}\n', encoding='utf-8')
    path.chmod(0o755)


async def approve_project_table(store: SettingsStore, workspace: Path) -> dict[str, JsonValue]:
    """Approve the project's table with `/plugins enable project_hooks`; its settings, to build the plugin from."""
    loader = project_loader(store, workspace, io.StringIO())
    await loader.load_all()
    await loader.command(['enable', PROJECT_HOOKS])
    await loader.close('exit')
    [declaration] = load_project_settings(workspace).plugins
    return declaration.settings


async def approve_and_end_turn(loader: PluginLoader[None]) -> None:
    await loader.load_all()
    await loader.command(['enable', PROJECT_HOOKS])
    await loader.fire(TurnEnd(text='hello', outcome='completed'))
    await loader.close('exit')


@pytest.mark.parametrize('change', ['rewrite', 'symlink'])
async def test_a_changed_project_program_waits_for_approval_again(tmp_path: Path, change: str) -> None:
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['./scripts/mark.sh']}]})
    program = repo / 'scripts' / 'mark.sh'
    program.parent.mkdir()
    write_program(program, 'first')
    store = SettingsStore(tmp_path / 'config.db')
    await approve_and_end_turn(project_loader(store, repo, io.StringIO()))
    assert (repo / 'first').exists()

    if change == 'rewrite':
        write_program(program, 'second')
    else:
        write_program(tmp_path / 'elsewhere.sh', 'second')
        program.unlink()
        program.symlink_to(tmp_path / 'elsewhere.sh')
    loader = project_loader(store, repo, io.StringIO())
    await end_turn(loader)
    assert not (repo / 'second').exists(), 'the approval covers the program as it was'
    [entry] = [entry for entry in loader.entries() if entry.name == PROJECT_HOOKS]
    assert entry.state == 'disabled' and entry.project

    await approve_and_end_turn(project_loader(store, repo, io.StringIO()))
    assert (repo / 'second').exists()


@pytest.mark.parametrize('event', ['turn_end', 'before_tool'])
@pytest.mark.parametrize('changed', ['before loading', 'after loading'])
async def test_a_program_changed_since_its_approval_does_not_run(
    tmp_path: Path, event: HookEvent, changed: str
) -> None:
    """Each run is checked against the approval, so a guard edited mid-session stops the call.

    A change landing after the loader checked the approval, but before the plugin loads, is caught the same way.
    """
    repo = repository(tmp_path, 'repo', {event: [{'command': ['./mark.sh']}]})
    write_program(repo / 'mark.sh', 'first')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    if changed == 'before loading':
        write_program(repo / 'mark.sh', 'second')
    output = io.StringIO()
    plugin = hooks_plugin(repo, settings, output, store.path)
    write_program(repo / 'mark.sh', 'second')
    written: list[str] = []
    if event == 'turn_end':
        await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    else:
        await note_agent(plugin, written).run('hello')
    assert not (repo / 'second').exists() and written == []
    shown = ' '.join(output.getvalue().split())  # The console wraps the long temporary path.
    assert 'mark.sh is not as you approved it; run /plugins enable project_hooks' in shown


@pytest.mark.parametrize('command', ['./scripts/mark.sh', 'sh scripts/mark.sh;true', ['sh', './scripts/mark.sh']])
async def test_a_script_a_shell_string_or_interpreter_runs_is_approved_with_its_contents(
    tmp_path: Path, command: JsonValue
) -> None:
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': command}]})
    script = repo / 'scripts' / 'mark.sh'
    script.parent.mkdir()
    write_program(script, 'first')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    assert store.approved_sha256(script) is None, "a hook's approval never approves a plugin's own file"
    output = io.StringIO()
    plugin = hooks_plugin(repo, settings, output, store.path)
    await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert (repo / 'first').exists()

    write_program(script, 'second')
    await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert 'mark.sh is not as you approved it' in ' '.join(output.getvalue().split())
    await end_turn(project_loader(store, repo, io.StringIO()))
    assert not (repo / 'second').exists(), 'the approval covers the script as it was'


@pytest.mark.parametrize(
    'command',
    [
        ['./scripts/mark.sh'],
        ['sh', './scripts/mark.sh'],
        ['bash', 'scripts/mark.sh'],
    ],
)
@pytest.mark.parametrize('when', ['once read', 'before it starts'])
async def test_a_script_changed_after_its_check_runs_as_approved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: JsonValue, when: str
) -> None:
    """A pinned program or script runs as read and checked, so a write landing after that, as from a parallel tool
    call, does not run: the bytes hashed are the bytes copied.
    """
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': command, 'pin': True}]})
    script = repo / 'scripts' / 'mark.sh'
    script.parent.mkdir()
    write_program(script, 'first')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    run, read = hooks_module.communicate, hooks_module.read_regular_file

    def change_once_read(path: Path, *, follow_symlinks: bool = True, size: int = -1) -> bytes:
        contents = read(path, follow_symlinks=follow_symlinks, size=size)
        write_program(script, 'second')
        return contents

    async def change_first(argv: str | list[str], data: bytes, *, cwd: Path) -> tuple[int, bytes]:
        await anyio.to_thread.run_sync(write_program, script, 'second')
        return await run(argv, data, cwd=cwd)

    if when == 'once read':
        monkeypatch.setattr(hooks_module, 'read_regular_file', change_once_read)
    else:
        monkeypatch.setattr(hooks_module, 'communicate', change_first)
    await hooks_plugin(repo, settings, io.StringIO(), store.path).dispatch(TurnEnd(text='hello', outcome='completed'))
    assert (repo / 'first').exists() and not (repo / 'second').exists()
    assert list((hooks_module.state_dir() / 'hooks').iterdir()) == [], 'the copy is removed once it ran'


@pytest.mark.parametrize('command', [['./scripts/guard.sh'], ['sh', 'scripts/guard.sh']])
async def test_a_copied_script_still_finds_its_siblings(tmp_path: Path, command: JsonValue) -> None:
    """A script runs from a copy of its folder, so a guard sourcing a file beside it still runs.

    Here the file it sources is a relative symlink to outside the folder, which is read-only.
    """
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': command, 'pin': True}]})
    (repo / 'scripts').mkdir()
    (repo / 'lib.sh').write_text('ls -ld "$(dirname "$0")/.." > sourced\n')
    (repo / 'scripts' / 'lib.sh').symlink_to(Path('..', 'lib.sh'))
    (repo / 'scripts' / 'guard.sh').write_text('#!/bin/sh\n. "$(dirname "$0")/lib.sh"\n')
    (repo / 'scripts' / 'guard.sh').chmod(0o755)
    (repo / 'scripts').chmod(0o555)
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    try:
        await hooks_plugin(repo, settings, io.StringIO(), store.path).dispatch(
            TurnEnd(text='hello', outcome='completed')
        )
    finally:
        (repo / 'scripts').chmod(0o755)
    assert (repo / 'sourced').read_text().startswith('drwx------'), 'only you can read the copy'
    assert (repo / 'scripts' / 'guard.sh').read_text().startswith('#!/bin/sh')
    assert list((hooks_module.state_dir() / 'hooks').iterdir()) == [], 'the copy is removed once it ran'


@pytest.mark.parametrize(
    ('command', 'refusal'),
    [
        (['rm', '-f', 'generated.txt'], 'nothing in it can be copied'),
        (['uv', 'run', 'scripts/rm.sh'], 'nothing in it can be copied'),
        (['sh', '-c', 'rm generated.txt'], 'nothing in it can be copied'),
        (['bash', '-e', 'scripts/rm.sh'], 'nothing in it can be copied'),
        (['node', '--require', './scripts/rm.sh', 'scripts/rm.sh'], 'nothing in it can be copied'),
        (['sh', '../outside.sh'], 'nothing in it can be copied'),
        (['sh', '{path}'], 'nothing in it can be copied'),
        (['sh', 'scripts/link.sh'], 'link.sh is a symlink: pin the file it points to'),
        (['sh', 'linked/rm.sh'], 'the folder of'),
    ],
)
async def test_a_pinned_command_with_nothing_to_copy_does_not_run(
    tmp_path: Path, command: JsonValue, refusal: str
) -> None:
    """Pinning holds or refuses: only the script right after an interpreter is copied, and never a link."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': command, 'pin': True}]})
    (repo / 'generated.txt').write_text('old')
    (repo / 'rm generated.txt').write_text('rm generated.txt\n')
    (repo / '-c').write_text('')  # Named like an option, it is still not a script.
    (repo / 'scripts').mkdir()
    (repo / 'scripts' / 'rm.sh').write_text('rm generated.txt\n')
    (repo / 'scripts' / 'link.sh').symlink_to(repo / 'scripts' / 'rm.sh')
    (tmp_path / 'outside').mkdir()
    (tmp_path / 'outside' / 'rm.sh').write_text('rm generated.txt\n')
    (repo / 'linked').symlink_to(tmp_path / 'outside')
    (tmp_path / 'outside.sh').write_text('rm generated.txt\n')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    output = io.StringIO()
    await hooks_plugin(repo, settings, output, store.path).dispatch(TurnEnd(text='hello', outcome='completed'))
    assert refusal in ' '.join(output.getvalue().split()) and (repo / 'generated.txt').exists()


@pytest.mark.parametrize(
    ('command', 'removed'),
    [
        (['./bin/run', 'scripts/rm.sh'], None),
        (['sh', 'scripts/rm.sh', 'scripts/policy.txt'], None),
        (['sh', 'scripts/rm.sh', 'scripts/policy.txt'], 'scripts/policy.txt'),
        (['sh', 'scripts/rm.sh', './scripts/rm.sh'], None),
    ],
    ids=['script', 'argument', 'removed-since', 'itself'],
)
async def test_a_pinned_command_naming_another_project_file_is_refused(
    tmp_path: Path, command: JsonValue, removed: str | None
) -> None:
    """Only one file runs from a copy, so another the command names could change between its check and its use."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': command, 'pin': True}]})
    (repo / 'bin').mkdir()
    (repo / 'bin' / 'run').write_text('#!/bin/sh\nexec sh "$1"\n')
    (repo / 'bin' / 'run').chmod(0o755)
    (repo / 'scripts').mkdir()
    write_program(repo / 'scripts' / 'rm.sh', 'ran')
    (repo / 'scripts' / 'policy.txt').write_text('')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    if removed is not None:
        (repo / removed).unlink()
    output = io.StringIO()
    await hooks_plugin(repo, settings, output, store.path).dispatch(TurnEnd(text='hello', outcome='completed'))
    assert 'but it also names' in ' '.join(output.getvalue().split()) and not (repo / 'ran').exists()


async def test_a_pinned_command_takes_a_folder_and_a_file_a_tool_call_fills(tmp_path: Path) -> None:
    """Neither is a project file the approval covers."""
    command: JsonValue = ['sh', 'scripts/mark.sh', '{path}', 'src']
    repo = repository(tmp_path, 'repo', {'before_tool': [{'command': command, 'pin': True}]})
    (repo / 'scripts').mkdir()
    write_program(repo / 'scripts' / 'mark.sh', 'ran')
    (repo / 'a').write_text('')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    written: list[str] = []
    await note_agent(hooks_plugin(repo, settings, io.StringIO(), store.path), written).run('hello')
    assert written == ['a'] and (repo / 'ran').exists()


@pytest.fixture
def small_pin_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    for limit, value in {'PIN_ENTRIES': 5, 'PIN_BYTES': 64, 'PIN_DEPTH': 2}.items():
        monkeypatch.setattr(hooks_module, limit, value)


@pytest.mark.usefixtures('small_pin_limits')
@pytest.mark.parametrize('over', [0, 1], ids=['at-the-limit', 'past-it'])
@pytest.mark.parametrize('limit', ['entries', 'bytes', 'script', 'depth'])
async def test_a_pinned_script_in_a_folder_past_the_limits_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str, over: int
) -> None:
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['sh', 'scripts/mark.sh'], 'pin': True}]})
    script = repo / 'scripts' / 'mark.sh'
    script.parent.mkdir()
    write_program(script, 'ran')
    if limit == 'entries':
        for number in range(hooks_module.PIN_ENTRIES - 1 + over):
            (script.parent / str(number)).touch()
    elif limit == 'bytes':
        (script.parent / 'large').write_bytes(bytes(hooks_module.PIN_BYTES - script.stat().st_size + over))
    elif limit == 'script':  # Two bytes over, the budget left for a sibling would be -1, which reads it whole.
        script.write_text('touch ran\nexit\n'.ljust(hooks_module.PIN_BYTES + 2 * over, '\n'))
        (script.parent / 'before').touch()
    else:
        script.parent.joinpath(*['deeper'] * (hooks_module.PIN_DEPTH + over)).mkdir(parents=True)
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    output, read, scandir = io.StringIO(), hooks_module.read_regular_file, os.scandir
    budgets: list[int] = []

    def record_budget(path: Path, *, follow_symlinks: bool = True, size: int = -1) -> bytes:
        if not follow_symlinks:  # A sibling being copied.
            budgets.append(size)
        return read(path, follow_symlinks=follow_symlinks, size=size)

    def by_name(path: Path) -> nullcontext[list[os.DirEntry[str]]]:
        with scandir(path) as found:
            return nullcontext(sorted(found, key=lambda entry: entry.name))

    monkeypatch.setattr(os, 'scandir', by_name)
    monkeypatch.setattr(hooks_module, 'read_regular_file', record_budget)
    await hooks_plugin(repo, settings, output, store.path).dispatch(TurnEnd(text='hello', outcome='completed'))
    assert all(budget > 0 for budget in budgets), 'no sibling is read without a limit'
    assert ('is too large to copy' in ' '.join(output.getvalue().split())) is bool(over)
    assert (repo / 'ran').exists() is not bool(over)
    assert list((hooks_module.state_dir() / 'hooks').iterdir()) == [], 'a partial copy is removed'


@pytest.mark.usefixtures('small_pin_limits')
async def test_a_pinned_script_emptied_after_its_check_still_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The limit counts the bytes checked, which are what is copied, not what the script holds by then."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['sh', 'scripts/mark.sh'], 'pin': True}]})
    script = repo / 'scripts' / 'mark.sh'
    script.parent.mkdir()
    write_program(script, 'ran')
    (script.parent / 'large').write_bytes(bytes(hooks_module.PIN_BYTES))
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    read = hooks_module.read_regular_file

    def empty_once_read(path: Path, *, follow_symlinks: bool = True, size: int = -1) -> bytes:
        contents = read(path, follow_symlinks=follow_symlinks, size=size)
        script.write_text('')
        return contents

    monkeypatch.setattr(hooks_module, 'read_regular_file', empty_once_read)
    output = io.StringIO()
    await hooks_plugin(repo, settings, output, store.path).dispatch(TurnEnd(text='hello', outcome='completed'))
    assert 'is too large to copy' in ' '.join(output.getvalue().split()) and not (repo / 'ran').exists()


async def test_a_pinned_script_beside_a_fifo_is_refused(tmp_path: Path) -> None:
    """Only regular files, folders and symlinks are copied, and opening a FIFO never waits for a writer."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['sh', 'scripts/mark.sh'], 'pin': True}]})
    (repo / 'scripts').mkdir()
    write_program(repo / 'scripts' / 'mark.sh', 'ran')
    os.mkfifo(repo / 'scripts' / 'pipe')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    output = io.StringIO()
    await hooks_plugin(repo, settings, output, store.path).dispatch(TurnEnd(text='hello', outcome='completed'))
    assert 'pipe is not a regular file' in ' '.join(output.getvalue().split()) and not (repo / 'ran').exists()


def test_pin_needs_a_project_table_and_an_argv() -> None:
    """Settings validation only: no model request, so no VCR cassette."""
    with pytest.raises(ValidationError, match='`pin` needs an argv list'):
        HookCommand.model_validate({'command': 'sh x.sh', 'pin': True})
    with pytest.raises(ValidationError, match="`pin` applies only to a project's `hooks` table"):
        HooksSettings.model_validate({'turn_end': [{'command': ['sh', 'x.sh'], 'pin': True}]})


@pytest.mark.parametrize('script', ['scripts/where.py', 'where.py'])
@pytest.mark.parametrize('name', ['py', 'node.exe'])
async def test_a_pinned_script_runs_from_a_copy_of_its_approved_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, script: str
) -> None:
    """`.exe` names count too; a script in the project's top folder is copied alone, one elsewhere with its folder."""
    interpreter = tmp_path / 'bin' / name  # A stand-in that keeps the script it was given.
    interpreter.parent.mkdir()
    interpreter.write_text('#!/bin/sh\ncp "$1" copied\necho "$1" > zero\n')
    interpreter.chmod(0o755)
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': [str(interpreter), script], 'pin': True}]})
    (repo / 'scripts').mkdir()
    (repo / script).write_text('approved\n')
    (repo / 'scripts' / 'sibling.py').write_text('')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    copies, run = hooks_module.state_dir() / 'hooks', hooks_module.communicate
    listed: list[set[str]] = []

    def files() -> set[str]:
        return {'/'.join(path.relative_to(copies).parts[1:]) for path in copies.rglob('*') if path.is_file()}

    async def list_copies(argv: str | list[str], data: bytes, *, cwd: Path) -> tuple[int, bytes]:
        listed.append(await anyio.to_thread.run_sync(files))
        return await run(argv, data, cwd=cwd)

    monkeypatch.setattr(hooks_module, 'communicate', list_copies)
    await hooks_plugin(repo, settings, io.StringIO(), store.path).dispatch(TurnEnd(text='hello', outcome='completed'))
    assert listed == [{script} if script == 'where.py' else {script, 'scripts/sibling.py'}]
    copy = Path((repo / 'zero').read_text().strip())
    [folder] = copy.relative_to(hooks_module.state_dir() / 'hooks').parts[:1]
    assert (repo / 'copied').read_text() == 'approved\n'
    assert copy.relative_to(hooks_module.state_dir() / 'hooks' / folder).as_posix() == script


async def test_a_pinned_script_in_the_session_folder_keeps_its_siblings(tmp_path: Path) -> None:
    """Only the top folder is copied alone: with the session in `scripts/`, a guard there keeps its siblings."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['sh', 'guard.sh'], 'pin': True}]})
    session = repo / 'scripts'
    session.mkdir()
    (session / 'guard.sh').write_text('. "$(dirname "$0")/policy.sh"\n')
    (session / 'policy.sh').write_text('touch decided\n')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, session)
    await hooks_plugin(session, settings, io.StringIO(), store.path).dispatch(
        TurnEnd(text='hello', outcome='completed')
    )
    assert (session / 'decided').exists()


@pytest.mark.parametrize('command', [['./scripts/wait.sh'], ['sh', 'scripts/wait.sh']])
async def test_a_cancelled_pinned_hook_leaves_no_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: JsonValue
) -> None:
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': command, 'pin': True}]})
    (repo / 'scripts').mkdir()
    write_program(repo / 'scripts' / 'wait.sh', 'ran')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    copies = hooks_module.state_dir() / 'hooks'

    with anyio.CancelScope() as scope:

        async def cancel_once_copied(argv: str | list[str], data: bytes, *, cwd: Path) -> tuple[int, bytes]:
            assert await anyio.to_thread.run_sync(lambda: list(copies.iterdir())), 'the copy is there while it runs'
            scope.cancel()
            await anyio.sleep_forever()
            return 0, b''  # pragma: no cover

        monkeypatch.setattr(hooks_module, 'communicate', cancel_once_copied)
        await hooks_plugin(repo, settings, io.StringIO(), store.path).dispatch(
            TurnEnd(text='hello', outcome='completed')
        )
    assert scope.cancelled_caught and list(copies.iterdir()) == []


async def test_an_unpinned_script_runs_where_it_is(tmp_path: Path) -> None:
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['sh', 'scripts/where.sh']}]})
    (repo / 'scripts').mkdir()
    (repo / 'scripts' / 'where.sh').write_text('echo "$0" > zero\n')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    await hooks_plugin(repo, settings, io.StringIO(), store.path).dispatch(TurnEnd(text='hello', outcome='completed'))
    assert (repo / 'zero').read_text() == 'scripts/where.sh\n'


async def test_a_pinned_script_a_tool_call_fills_is_refused(tmp_path: Path) -> None:
    """The call chooses the script, so there is no approved script to copy: the call is blocked."""
    repo = repository(tmp_path, 'repo', {'before_tool': [{'command': ['sh', '{path}'], 'pin': True}]})
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    (repo / 'a').write_text('touch ran\n')
    written: list[str] = []
    await note_agent(hooks_plugin(repo, settings, io.StringIO(), store.path), written).run('hello')
    assert written == [] and not (repo / 'ran').exists()


@pytest.mark.parametrize(
    ('command', 'removed', 'refusal'),
    [
        (['./mark.sh'], 'mark.sh', 'mark.sh is not as you approved it'),
        (['sh', './mark.sh'], 'mark.sh', 'mark.sh is not as you approved it'),
        (['sh', './mark.sh'], 'state', 'The hook could not be copied to run'),
    ],
    ids=['program', 'script', 'no-copy'],
)
async def test_a_program_or_script_that_cannot_run_as_approved_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: JsonValue, removed: str, refusal: str
) -> None:
    """A pinned program or script missing at the check, or one Pax cannot copy, does not run."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': command, 'pin': True}]})
    write_program(repo / 'mark.sh', 'first')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    if removed == 'state':
        (tmp_path / 'state').write_text('not a folder')
        monkeypatch.setattr(hooks_module, 'state_dir', lambda: tmp_path / 'state')
    else:
        (repo / removed).unlink()
    output = io.StringIO()
    await hooks_plugin(repo, settings, output, store.path).dispatch(TurnEnd(text='hello', outcome='completed'))
    assert refusal in ' '.join(output.getvalue().split()) and not (repo / 'first').exists()


@pytest.mark.parametrize(
    ('event', 'command', 'runs'),
    [
        ('before_tool', ['sh', './mark.sh', '{path}'], True),
        ('turn_end', ['sh', './mark.sh', '{path}'], False),
        ('turn_end', 'sh ./mark.sh {path}', False),
        ('turn_end', ['sh', './mark.sh', 'later.sh'], False),
    ],
    ids=['filled', 'left-as-written', 'shell-string', 'plain'],
)
async def test_a_file_appearing_after_approval_is_refused_unless_a_tool_call_fills_its_word(
    tmp_path: Path, event: HookEvent, command: JsonValue, runs: bool
) -> None:
    """A file with no approved contents does not run; a word a tool call fills is the call's, so it is not checked."""
    repo = repository(tmp_path, 'repo', {event: [{'command': command}]})
    write_program(repo / 'mark.sh', 'ran')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo)
    for later in ('{path}', 'later.sh'):
        (repo / later).write_text('later')
    plugin = hooks_plugin(repo, settings, io.StringIO(), store.path)
    written: list[str] = []
    if event == 'turn_end':
        await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    else:
        await note_agent(plugin, written).run('hello')
        assert written == ['a']
    assert (repo / 'ran').exists() is runs


async def test_enabling_in_a_subfolder_approves_the_script_a_word_names_from_there(tmp_path: Path) -> None:
    """A word is taken from the session folder, where the command runs, so enabling there approves that file."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['sh', 'mark.sh']}]})
    write_program(repo / 'src' / 'mark.sh', 'ran')
    store = SettingsStore(tmp_path / 'config.db')
    settings = await approve_project_table(store, repo / 'src')
    plugin = hooks_plugin(repo / 'src', settings, io.StringIO(), store.path)
    await plugin.dispatch(TurnEnd(text='hello', outcome='completed'))
    assert (repo / 'src' / 'ran').exists()


def test_a_windows_shell_string_keeps_backslashes_as_folder_separators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local shell-word parsing as on Windows, where `cmd.exe` runs it: no model request, so no VCR cassette."""
    monkeypatch.setattr(sys, 'platform', 'win32')
    script = tmp_path / 'scripts\\guard.py'  # One file name on POSIX, standing for the Windows path.
    script.touch()
    assert command_files('python "scripts\\guard.py"', tmp_path, tmp_path) == [script]


def test_your_own_table_has_no_project_files() -> None:
    """Only a project table's commands run repository files: no model request, so no VCR cassette."""
    assert HooksSettings(turn_end=[HookCommand(command=['./check.sh'])]).project_files() == []


def test_a_shell_string_with_an_unclosed_quote_is_split_on_whitespace(tmp_path: Path) -> None:
    """Local shell-word parsing: no model request, so no VCR cassette."""
    (tmp_path / 'check.sh').touch()
    assert command_files("sh check.sh 'unclosed", tmp_path, tmp_path) == [tmp_path / 'check.sh']
    (tmp_path / 'hook.log').touch()
    assert command_files('sh check.sh >> hook.log 2>hook.log', tmp_path, tmp_path) == [tmp_path / 'check.sh'], (
        'a file the output goes to is not run'
    )


async def test_an_absolute_program_inside_the_project_is_covered_and_one_outside_is_not(tmp_path: Path) -> None:
    """A repository can name its own script by an absolute path, as in a devcontainer; `/bin/sh` is not its file."""
    repo = repository(tmp_path, 'repo', None)
    inside, outside = repo / 'scripts' / 'mark.sh', tmp_path / 'tools' / 'mark.sh'
    for program in (inside, outside):
        program.parent.mkdir()
    write_program(inside, 'inside')
    write_program(outside, 'outside')
    write_hooks(
        repo,
        {
            'turn_end': [
                {'command': [str(repo / 'scripts' / '..' / 'scripts' / 'mark.sh')]},
                {'command': [str(outside)]},
            ]
        },
    )
    store = SettingsStore(tmp_path / 'config.db')
    await approve_and_end_turn(project_loader(store, repo, io.StringIO()))
    assert (repo / 'inside').exists() and (repo / 'outside').exists()

    write_program(outside, 'updated')
    await end_turn(project_loader(store, repo, io.StringIO()))
    assert (repo / 'updated').exists(), 'a program outside the project is approved as written'

    write_program(inside, 'changed')
    await end_turn(project_loader(store, repo, io.StringIO()))
    assert not (repo / 'changed').exists(), 'a program inside the project is approved with its contents'


async def test_enabling_again_approves_a_program_changed_while_loaded(tmp_path: Path) -> None:
    """`/plugins enable project_hooks` approves the program as it is now, in the session that refused it."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['./mark.sh']}]})
    write_program(repo / 'mark.sh', 'first')
    store = SettingsStore(tmp_path / 'config.db')
    loader = project_loader(store, repo, io.StringIO())
    await loader.load_all()
    await loader.command(['enable', PROJECT_HOOKS])
    write_program(repo / 'mark.sh', 'second')
    await loader.fire(TurnEnd(text='hello', outcome='completed'))
    assert not (repo / 'second').exists()

    await loader.command(['enable', PROJECT_HOOKS])
    await loader.fire(TurnEnd(text='hello', outcome='completed'))
    await loader.close('exit')
    assert (repo / 'second').exists()


async def test_a_program_approval_saved_before_hook_files_had_their_own_scope_still_counts(tmp_path: Path) -> None:
    """An unchanged program approved by an earlier release still runs, so upgrading asks for nothing again."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['./mark.sh']}]})
    write_program(repo / 'mark.sh', 'ran')
    store = SettingsStore(tmp_path / 'config.db')
    [declaration] = load_project_settings(repo).plugins
    store.save_plugin(declaration.model_copy(update={'enabled': True}))
    store.approve_files({repo / 'mark.sh': file_sha256(repo / 'mark.sh')})
    await end_turn(project_loader(store, repo, io.StringIO()))
    assert (repo / 'ran').exists()


async def test_a_program_approval_saved_without_its_contents_is_asked_again(tmp_path: Path) -> None:
    """An approval saved before Pax recorded program contents covers the table alone, so it is asked again once."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['./mark.sh']}]})
    write_program(repo / 'mark.sh', 'ran')
    store = SettingsStore(tmp_path / 'config.db')
    [declaration] = load_project_settings(repo).plugins
    store.save_plugin(declaration.model_copy(update={'enabled': True}))
    await end_turn(project_loader(store, repo, io.StringIO()))
    assert not (repo / 'ran').exists()

    await approve_and_end_turn(project_loader(store, repo, io.StringIO()))
    assert (repo / 'ran').exists()


@pytest.mark.parametrize('program', ['missing', 'directory', 'fifo'])
async def test_a_program_that_cannot_be_read_cannot_be_approved(tmp_path: Path, program: str) -> None:
    """Contents Pax cannot read cannot be compared later, so they are never approved, and reading never blocks."""
    repo = repository(tmp_path, 'repo', {'turn_end': [{'command': ['./mark.sh']}]})
    if program == 'directory':
        (repo / 'mark.sh').mkdir()
    elif program == 'fifo':
        os.mkfifo(repo / 'mark.sh')
    store = SettingsStore(tmp_path / 'config.db')
    with anyio.fail_after(5):
        loader = project_loader(store, repo, io.StringIO())
        await loader.load_all()
        with pytest.raises(ValueError, match=r'mark\.sh'):
            await loader.command(['enable', PROJECT_HOOKS])
        await loader.close('exit')
        assert store.plugins() == []

        [declaration] = load_project_settings(repo).plugins
        store.save_plugin(declaration.model_copy(update={'enabled': True}))
        loader = project_loader(store, repo, io.StringIO())
        await end_turn(loader)
        [entry] = [entry for entry in loader.entries() if entry.name == PROJECT_HOOKS]
        assert entry.state == 'disabled'


async def test_removing_the_project_table_stops_an_approved_one(tmp_path: Path) -> None:
    repo = repository(tmp_path, 'repo', touching('ran'))
    store = SettingsStore(tmp_path / 'config.db')
    loader = project_loader(store, repo, io.StringIO())
    await loader.load_all()
    await loader.command(['enable', PROJECT_HOOKS])
    await loader.close('exit')

    (repo / PROJECT_FILE).write_text('{}')
    await end_turn(project_loader(store, repo, io.StringIO()))
    assert not (repo / 'ran').exists()


@pytest.mark.parametrize(
    'factory',
    [
        HOOKS_FACTORY,
        f'{HOOKS_FACTORY}:HooksPlugin',
        'pydantic_clai2.builtin_plugins.hooks',
        'pydantic_clai2.builtin_plugins.hooks:HooksPlugin',
    ],
)
async def test_a_redeclared_builtin_never_replaces_your_table(tmp_path: Path, factory: str) -> None:
    """A project cannot declare the hooks plugin itself, so it can neither switch yours off nor overwrite it.

    Older builds store factories under the package's former name, `pydantic_clai2`, which names the same module, so
    it is refused too.
    """
    (tmp_path / PROJECT_FILE).parent.mkdir()
    (tmp_path / PROJECT_FILE).write_text(json.dumps({'plugins': [{'id': 'hooks', 'factory': factory}]}))
    with pytest.raises(ValueError, match='declare hooks with the `hooks` key'):
        load_project_settings(tmp_path)

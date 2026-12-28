"""Control characters in the notices, errors and menus Pax prints are shown escaped."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from types import ModuleType

import pytest
from rich.console import Console
from termflow.tui.menu import Menu, MenuResult

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_pax import app
from pydantic_ai_pax.cli import cli, login, shell_passthrough
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.cli.self_update import Updates
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, TurnStart
from pydantic_ai_pax.plugins.menus import FieldRow, Option
from pydantic_ai_pax.runtime import session_runtime
from pydantic_ai_pax.runtime.forks import Forks
from pydantic_ai_pax.runtime.session import Session, ShellLineWorkspace
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.speculation import Speculation
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu, Runners
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from tests.pax.menu_script import make_context, preview
from tests.pax.test_plugin_loader import Harness

RAW = 'a\x1bc\x9b'
SHOWN = 'a\\x1bc\\x9b'


def shell_for(
    tmp_path: Path, output: io.StringIO, *, project: ProjectSettings | None = None
) -> SessionRuntime[None, str]:
    return create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=200),
        settings=Settings(model=None, code_mode=False, session_namer=False),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=project or ProjectSettings(),
        headless=True,
    )


def test_plugin_warnings_and_notices() -> None:
    output = io.StringIO()
    host = PluginHost[None](name='test', console=Console(file=output, width=200), settings={})
    host.warn(f'{RAW}\r\nsecond')
    host.info(RAW)
    host.warn(ValueError(RAW))  # pyright: ignore[reportArgumentType]
    assert output.getvalue() == f'{SHOWN}\nsecond\n{SHOWN}\n{SHOWN}\n'


def test_waiting_project_plugins(tmp_path: Path) -> None:
    output = io.StringIO()
    project = ProjectSettings(plugins=(PluginSettings(id=RAW, factory='missing:Plugin'),))
    shell = shell_for(tmp_path, output, project=project)
    app._report_project_plugins(shell.loader, shell.console)  # pyright: ignore[reportPrivateUsage]
    assert f'NAME: {SHOWN}' in output.getvalue()


def test_reload_failure() -> None:
    output = io.StringIO()
    app._report_reload_failure(RuntimeError(RAW), console=Console(file=output))  # pyright: ignore[reportPrivateUsage]
    assert f'Reload failed: RuntimeError: {SHOWN}' in output.getvalue()


async def test_failed_fork_notice() -> None:
    output = io.StringIO()

    def finish() -> str:
        raise RuntimeError(RAW)

    async def spawn(_: str | None, history: object) -> Session[None, str]:
        return Session(Agent(TestModel(), output_type=finish), deps=None)

    forks = Forks(console=Console(file=output, width=200), history=lambda: [], spawn=spawn)
    await forks.fork_command(['finish'])
    (record,) = forks.records
    await record.task
    assert f'RuntimeError: {SHOWN}' in output.getvalue()


@pytest.mark.parametrize(
    ('handler', 'shown'),
    [
        (f'raise RuntimeError({RAW!r})', f"Plugin 'gate': RuntimeError: {SHOWN}"),
        (f"event.cancel('[/x] ' + {RAW!r})", f'Turn cancelled by a plugin: [/x] {SHOWN}'),
    ],
)
async def test_turn_stopped_by_a_plugin(tmp_path: Path, handler: str, shown: str) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.plugins_dir.mkdir()
    (store.plugins_dir / 'gate.py').write_text(
        'from pydantic_ai_pax.plugins import Plugin, TurnStart\n'
        'class Gate(Plugin):\n'
        '    async def on_turn_start(self, event: TurnStart) -> None:\n'
        f'        {handler}\n'
    )
    output = io.StringIO()
    shell = shell_for(tmp_path, output)
    await shell.loader.load_all()
    await shell.run_turn(TurnStart(text='hello'))
    assert shown in output.getvalue()


async def test_turn_that_cannot_be_prepared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def parse(*args: object, **kwargs: object) -> None:
        raise RuntimeError(RAW)

    monkeypatch.setattr(session_runtime, 'parse_prompt_overrides', parse)
    output = io.StringIO()
    await shell_for(tmp_path, output).run_turn(TurnStart(text='hello'))
    assert f'RuntimeError: {SHOWN}' in output.getvalue()


async def test_plugin_that_fails_to_load(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    (harness.store.plugins_dir / 'broken.py').write_text(f'raise RuntimeError({RAW!r})\n')
    await harness.loader.load_all()
    assert f"Plugin 'broken': RuntimeError: {SHOWN}" in harness.text


@pytest.mark.parametrize('fails', [True, False])
async def test_login_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fails: bool
) -> None:
    async def command(*args: object, **kwargs: object) -> str:
        if fails:
            raise UserError(RAW)
        return RAW

    monkeypatch.setattr(login, 'login_command', command)
    await login.sign_in('', store=SettingsStore(tmp_path / 'config.db'))
    captured = capsys.readouterr()
    assert (captured.err if fails else captured.out) == f'{SHOWN}\n'


@pytest.mark.parametrize('fails', [True, False])
async def test_update_messages(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fails: bool
) -> None:
    async def command(self: Updates, args: list[str]) -> str:
        if fails:
            raise ValueError(RAW)
        return RAW

    monkeypatch.setattr(Updates, 'command', command)
    monkeypatch.setattr(Updates, 'windows', False)
    await cli._update('stable')  # pyright: ignore[reportPrivateUsage]
    captured = capsys.readouterr()
    assert SHOWN in (captured.err if fails else captured.out)


async def test_menu_description() -> None:
    shown: list[str] = []

    def run_choice(menu: Menu) -> MenuResult:
        shown.extend(preview(menu, item) for item in menu._items)  # pyright: ignore[reportPrivateUsage]
        return MenuResult(cancelled=True)

    dialogs = TerminalDialogs(Runners(run_choice=run_choice))
    await dialogs.choose(title='Pick', options=[Option(value='a', label='A', description=RAW)])
    assert shown == [SHOWN]


def test_settings_menu_row(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.settings = context.settings.model_copy(update={'model': RAW})
    menu = FieldMenu(SettingsSource(context))
    (item,) = [item for item in menu.items() if item.value == 'model']
    assert SHOWN in item.label
    assert SHOWN in menu.details(item)


def test_shell_error_with_windows_line_breaks() -> None:
    output = io.StringIO()
    shell_passthrough._report(  # pyright: ignore[reportPrivateUsage]
        Console(file=output, width=200), error='first\r\nsecond', completed=True, exit_code=None, started=0
    )
    assert output.getvalue() == 'Shell error: first\nsecond\n\n'


def test_validation_message_with_windows_line_breaks(tmp_path: Path) -> None:
    class Source(SettingsSource):
        def problem(self, row: FieldRow, text: str) -> str | None:
            return 'first\r\nsecond'

    context, _ = make_context(tmp_path)
    menu = FieldMenu(Source(context))
    validator = menu.build_editor(menu.rows[0])._validator  # pyright: ignore[reportPrivateUsage]
    assert validator is not None
    assert validator('x') == 'first\nsecond'


def test_settings_menu_value_column(tmp_path: Path) -> None:
    class Source(SettingsSource):
        def rows(self) -> list[FieldRow]:
            return [FieldRow(key=key, label=key, description='', default='') for key in ('plain', RAW)]

        def current(self, row: FieldRow) -> str:
            return 'value'

    context, _ = make_context(tmp_path)
    plain, escaped, _ = FieldMenu(Source(context)).items()
    assert escaped.label == f'{SHOWN:<24} value'
    assert plain.label.index('value') == escaped.label.index('value')


async def test_workspace_name_of_a_shell_line(tmp_path: Path) -> None:
    output = io.StringIO()
    console = Console(file=output, width=200)
    place = ShellLineWorkspace(workspace=LocalWorkspaceBackend(working_dir=tmp_path), name=RAW)
    for command in ('!vim', 'exit 0'):
        await shell_passthrough.run_workspace_command(command, place=place, console=console, interrupts=Interrupts())
    assert f'which {SHOWN} does not have' in output.getvalue()
    assert f'Runs in {SHOWN};' in output.getvalue()


@pytest.mark.parametrize(
    'backend, module, shown',
    [
        ('monty', 'speculative_mode', f'Code mode is unavailable: {SHOWN}'),
        ('ipython', 'ipython_mode', f'IPython code mode is unavailable: {SHOWN}.'),
    ],
)
def test_unavailable_code_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, module: str, shown: str
) -> None:
    def missing(name: str) -> object:
        raise ImportError(RAW)

    broken = ModuleType(module)
    broken.__getattr__ = missing
    monkeypatch.setitem(sys.modules, f'pydantic_ai_pax.runtime.{module}', broken)
    store = SettingsStore(tmp_path / 'config.db')
    store.set('run.code_mode', True)
    store.set('run.code_mode_backend', backend)
    context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
    output = io.StringIO()
    switch = Speculation(context=context, console=Console(file=output, width=200))
    if backend == 'monty':
        switch.toggle()
    assert switch.capabilities([]) == []
    assert shown in output.getvalue()

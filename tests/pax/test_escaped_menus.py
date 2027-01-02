"""Control characters in the menu rows and worktree lines Pax prints are shown escaped."""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import anyio
import pytest
from rich.console import Console
from rich.text import Text
from termflow.tui import MenuBuilder
from termflow.tui.menu import Menu, MenuResult

from pydantic_ai_pax.cli import cli, headless
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.credential_store import save_credentials
from pydantic_ai_pax.config.managed import load_managed_settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore, StoredAccount
from pydantic_ai_pax.models import connections
from pydantic_ai_pax.plugins.menus import FieldRow
from pydantic_ai_pax.plugins.sign_in import warn_if_signed_out
from pydantic_ai_pax.runtime import session_runtime, worktrees
from pydantic_ai_pax.runtime.tasks import BackgroundCandidate
from pydantic_ai_pax.ui.menus import accounts_menu, dialogs
from pydantic_ai_pax.ui.menus.accounts_menu import AccountsMenu, choose_account
from pydantic_ai_pax.ui.menus.background_picker import build_background_menu
from pydantic_ai_pax.ui.menus.chain_menu import edit_chain
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu, Runners
from pydantic_ai_pax.ui.menus.frame import pane_width
from pydantic_ai_pax.ui.menus.key_menu import build_keys_menu
from pydantic_ai_pax.ui.menus.model_menu import ModelMenu, build_model_settings_picker
from pydantic_ai_pax.ui.menus.model_picker import build_model_picker
from pydantic_ai_pax.ui.menus.plugin_menu import PluginMenu
from pydantic_ai_pax.ui.menus.spinner_picker import SpinnerPicker
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.spinners import Spinner, Spinners
from pydantic_ai_pax.ui.rendering.welcome import print_welcome
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.menu_script import make_context, preview
from tests.pax.test_escaped_notices import shell_for
from tests.pax.test_worktree_cleanup import git

RAW = 'a\x1bc\x9b'
SHOWN = 'a\\x1bc\\x9b'


def rows(menu: Menu) -> list[str]:
    return [item.label for item in menu._items]  # pyright: ignore[reportPrivateUsage]


def plugin_menu(tmp_path: Path, plugin: str) -> PluginMenu[None]:
    shell = shell_for(
        tmp_path,
        io.StringIO(),
        project=ProjectSettings(plugins=(PluginSettings(id=plugin, factory='missing:Plugin', enabled=False),)),
    )

    def apply(action: object) -> None:
        raise AssertionError('no key is pressed')  # pragma: no cover

    return PluginMenu(shell.loader, apply=apply)


def test_plugin_menu_keeps_its_colors(tmp_path: Path) -> None:
    menu = plugin_menu(tmp_path, RAW)
    item = menu.items()[0]
    assert SHOWN in item.label
    assert theme.paint('off   ', role=theme.MUTED) in item.description
    assert theme.paint(SHOWN, role=theme.ACCENT) in menu.details(item)


def test_spinner_menu_keeps_its_colors() -> None:
    spinner = Spinner(name=RAW, frames=(RAW,), interval=1, description=RAW)
    picker = SpinnerPicker(Spinners(selected=lambda: RAW, registered=lambda: [spinner]))
    menu = picker.build()
    (item,) = [item for item in menu._items if item.value == RAW]  # pyright: ignore[reportPrivateUsage]
    assert item.label == f'{SHOWN} (current)'
    shown = preview(menu, item)
    assert f'{theme.sgr(theme.ACCENT)}{SHOWN}\x1b[0m' in shown
    assert f'\n{SHOWN}\n' in shown
    assert '\x9b' not in shown


class NoteSource:
    title = 'Notes'

    def rows(self) -> list[FieldRow]:
        return [FieldRow(key='k', label='K', description='', default='', note=RAW)]

    def current(self, row: FieldRow) -> str:
        return ''

    def problem(self, row: FieldRow, text: str) -> str | None:
        return None  # pragma: no cover

    def apply(self, row: FieldRow, raw: str) -> str:
        return ''  # pragma: no cover

    def reset(self, row: FieldRow) -> str:
        return ''  # pragma: no cover


def test_field_menu_keeps_its_colors() -> None:
    item, _ = FieldMenu(NoteSource()).items()
    assert item.description == f'{theme.sgr(theme.MUTED)}{SHOWN}'


def test_accounts_menus(tmp_path: Path) -> None:
    store = make_context(tmp_path)[0].store
    for profile in (None, 'work'):
        save_credentials(account='openai-codex' if profile is None else 'openai-codex@work', value='{}')
        store.add_account(StoredAccount(provider='openai-codex', profile=profile))
        store.rename_account(provider='openai-codex', profile=profile, label=RAW)
    menu = AccountsMenu(store)
    item = menu.items()[1]
    assert SHOWN in item.label
    assert SHOWN in menu.details(item)
    shown: list[str] = []

    def run_choice(choice: Menu) -> MenuResult:
        shown.extend(rows(choice))
        return MenuResult(cancelled=True)

    choose_account(store, 'openai-codex:gpt-6', Runners(run_choice=run_choice))
    assert any(SHOWN in label for label in shown)


def test_model_menus(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    model = f'{RAW}:{RAW}'
    context.store.add_model(name=model)
    context.settings = context.settings.model_copy(update={'model': model})
    listed = f'{SHOWN}:{SHOWN}'

    menu = ModelMenu(context, provider=RAW)
    item = menu.items()[0]
    assert item.label == f'{listed} (current)'
    assert f'provider  {SHOWN}' in menu.details(item)
    assert SHOWN in rows(ModelMenu(context).build_providers())
    settings = build_model_settings_picker(context=context, current=model)
    (item,) = [item for item in settings._items if item.value == model]  # pyright: ignore[reportPrivateUsage]
    assert item.label == listed
    assert listed in preview(settings, item)
    assert f'{listed} (current)' in rows(build_model_picker(context, message=''))


def test_chain_editor(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_chain(name='c', models=[RAW, 'openai:gpt-5'])
    shown: list[str] = []

    def run_list(menu: Menu) -> MenuResult:
        items = menu._items  # pyright: ignore[reportPrivateUsage]
        shown.extend((items[0].label, preview(menu, items[0])))
        return MenuResult(cancelled=True)

    edit_chain(context, 'c', Runners(run_list=run_list))
    assert shown[0] == f'1. {SHOWN}'
    assert shown[1].startswith(SHOWN)


def test_keys_menu() -> None:
    menu = build_keys_menu(names=[RAW], message=RAW)
    items = menu._items  # pyright: ignore[reportPrivateUsage]
    assert items[0].label == SHOWN
    assert SHOWN in [item.label for item in items[1:]]
    assert '\x9b' not in preview(menu, items[0])


def test_discovered_models(monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[str] = []

    def slash_search(builder: MenuBuilder, **kwargs: object) -> Menu:
        menu = builder.build()
        shown.extend(rows(menu))
        monkeypatch.setattr(menu, 'run', lambda: MenuResult(cancelled=True))
        return menu

    monkeypatch.setattr(connections, 'slash_search', slash_search)
    connections.choose_discovered_model([RAW], label='Local')
    assert shown == [SHOWN]


def test_background_menu() -> None:
    menu = build_background_menu([BackgroundCandidate(kind='tool', id='1', name='t', label=RAW, detail=RAW)])
    items = menu._items  # pyright: ignore[reportPrivateUsage]
    assert items[0].label == SHOWN
    assert preview(menu, items[0]) == SHOWN
    assert f'- {SHOWN}' in preview(menu, items[1])


def test_welcome_worktree_notice() -> None:
    output = io.StringIO()
    worktree = worktrees.Worktree(path=Path(RAW), branch=RAW, head='x', created=True)
    print_welcome(ProjectSettings(), Console(file=output, width=200), worktree=worktree)
    assert f'Worktree: {SHOWN} (branch: {SHOWN})' in output.getvalue()


def test_launch_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / RAW
    folder.mkdir()
    worktree = worktrees.Worktree(path=folder, branch=RAW, head='x', created=True)
    cli._report_kept_worktree(worktree)  # pyright: ignore[reportPrivateUsage]
    assert f'{SHOWN} (branch: {SHOWN}).' in capsys.readouterr().err

    def open_worktree(*, name: str) -> worktrees.Worktree:
        return worktree

    store = make_context(tmp_path)[0].store
    monkeypatch.setattr(worktrees, 'open_worktree', open_worktree)
    monkeypatch.chdir(tmp_path)
    cli._enter_worktree(name='w', headless=True, store=store)  # pyright: ignore[reportPrivateUsage]
    assert f'{SHOWN} (branch: {SHOWN}).' in capsys.readouterr().err

    monkeypatch.chdir(folder)
    args = argparse.Namespace(continue_session=True, resume=None, fork_session=False)
    cli._continue_session(args, store)  # pyright: ignore[reportPrivateUsage]
    assert f'{SHOWN}; starting a new one.' in capsys.readouterr().err


def test_worktree_cleanup_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    worktree = worktrees.Worktree(path=tmp_path / RAW, branch=RAW, head='x', created=True)
    assert worktrees.kept_checkout(worktree.path, store=make_context(tmp_path)[0].store) is None
    assert SHOWN in capsys.readouterr().err

    repo = tmp_path / 'repo'
    repo.mkdir()
    git(repo, 'init')
    git(repo, 'config', 'user.name', 'Test')
    git(repo, 'config', 'user.email', 'test@example.com')
    git(repo, 'commit', '--allow-empty', '-m', 'Initial')
    git(repo, 'worktree', 'add', '-b', 'feature', str(worktree.path))
    git(repo, 'update-ref', 'refs/remotes/origin/feature', 'HEAD')  # Nothing is left to push.
    monkeypatch.chdir(repo)
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)
    worktrees.offer_worktree_cleanup(worktree=replace(worktree, remove_if_pushed=True))
    assert f'{SHOWN}. Branch kept.' in capsys.readouterr().out


def test_managed_settings_warning(tmp_path: Path) -> None:
    path = tmp_path / 'managed-settings.json'
    path.write_text(json.dumps({'defaults': {RAW: 1}}))
    with pytest.warns(UserWarning) as caught:
        load_managed_settings(path)
    assert f'ignoring defaults.{SHOWN}: ' in str(caught[0].message)


async def test_linked_lines_fold_at_their_shown_width(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dialogs, 'terminal_size', lambda: (81, 24))  # A 37-column preview.
    previews: list[str] = []

    def run_choice(menu: Menu) -> MenuResult:
        previews.append(preview(menu, menu._items[0]))  # pyright: ignore[reportPrivateUsage]
        return MenuResult(cancelled=True)

    async def forever(show: Callable[[str], None]) -> None:
        await anyio.sleep_forever()

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert not await TerminalDialogs(Runners(run_choice=run_choice)).wait(
            title='Signing in', description='\x9b' * 10 + ' https://example.com/abc', task=forever
        )
    (linked,) = previews
    rows_shown = linked.split('\n')
    assert '\x9b' not in linked
    assert all(Text.from_ansi(row).cell_len <= 37 for row in rows_shown)


def test_accounts_notice_wraps_at_its_shown_width(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accounts_menu, 'terminal_size', lambda: (80, 24))
    menu = AccountsMenu(make_context(tmp_path)[0].store)
    menu.notice = 'x\x9b' * 40 + '\r\nlast'
    lines = menu.details(menu.items()[-1]).split('\n')
    notice = lines[lines.index('') + 1 :]
    shown = ''.join(notice)
    assert '\\x9b' in shown
    assert '\\x0d' not in shown
    assert max(len(line) for line in notice) <= pane_width(80, 46)


async def test_headless_resume_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def resume_warning(notice: str) -> str:
        return RAW

    monkeypatch.setattr(headless, '_resume_warning', resume_warning)
    await headless.run_headless(
        text='hello',
        settings=Settings(model='test', code_mode=False, session_namer=False),
        store=SettingsStore(tmp_path / 'config.db'),
        project=ProjectSettings(),
    )
    assert SHOWN in capsys.readouterr().err


async def test_resume_notice_of_a_session_without_a_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = io.StringIO()
    shell = shell_for(tmp_path, output)

    async def start(**kwargs: object) -> str:
        return RAW

    def ready() -> None:
        raise RuntimeError('stop before reading input')

    monkeypatch.setattr(shell.sessions, 'start', start)
    with pytest.raises(RuntimeError, match='stop before reading input'):
        await shell.serve(resume='id', ready=ready)
    assert SHOWN in output.getvalue()


class SignedOut:
    service = RAW
    setup = 'Run /login.'

    def signed_in(self) -> bool | None:
        return None

    def sign_out(self) -> None:
        raise AssertionError('nothing signs out')  # pragma: no cover

    async def sign_in(self, *, show: Callable[[str], object]) -> object:
        raise AssertionError('nothing signs in')  # pragma: no cover


async def test_signed_out_plugin_notice() -> None:
    output = io.StringIO()
    await warn_if_signed_out(SignedOut(), Console(file=output, width=200))
    assert f'Could not tell whether {SHOWN} is signed in' in output.getvalue()


async def test_update_menu_messages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = io.StringIO()
    shell = shell_for(tmp_path, output)

    async def run_settings_menu(menu: object) -> list[str]:
        menus_run.append(menu)
        return [RAW]

    def update_menu(context: object, updates: object, *, run: Callable[[str], None], **kwargs: object) -> object:
        run('now')
        return object()

    async def command(args: list[str]) -> str:
        return 'done'

    def restart_refusal() -> None:
        return None

    menus_run: list[object] = []
    monkeypatch.setattr(session_runtime, 'run_settings_menu', run_settings_menu)
    monkeypatch.setattr(session_runtime, 'update_menu', update_menu)
    monkeypatch.setattr(shell.updates, 'command', command)
    monkeypatch.setattr(shell, 'terminal', object())
    monkeypatch.setattr(shell, 'restart_refusal', restart_refusal)
    assert await shell.update([]) == 'done'
    assert SHOWN in output.getvalue()

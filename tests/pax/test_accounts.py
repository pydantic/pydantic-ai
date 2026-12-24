"""`/accounts`: listing, adding, ordering, and signing out of accounts, and `PROVIDER@*` pooling."""

import io
import json
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

import anyio
import anyio.lowlevel
import httpx2
import keyring
import pytest
from pydantic import ValidationError
from rich.console import Console
from termflow.tui import MenuItem
from termflow.tui.keys import Key
from termflow.tui.menu import MenuResult

from pydantic_ai import Agent
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelHTTPError, UserError
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai_codex import OpenAICodexProvider
from pydantic_ai_pax.auth import CodexAuth, login_command
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.credential_store import has_credentials, save_credentials
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore, StoredAccount
from pydantic_ai_pax.errors import error_message
from pydantic_ai_pax.models import SignInCancelled, accounts as accounts_module, key_profiles
from pydantic_ai_pax.models.accounts import (
    Account,
    LoginChoice,
    account_settings,
    accounts,
    login_choices,
    login_target,
    pool,
    remember,
    sign_out,
)
from pydantic_ai_pax.models.resolver import CodexProviderHold, ModelResolver
from pydantic_ai_pax.plugins import ModelProvider, PluginLogin
from pydantic_ai_pax.plugins.menus import Dialogs
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus import accounts_menu
from pydantic_ai_pax.ui.menus.accounts_menu import (
    AccountsMenu,
    account_options,
    accounts_settings_menu,
    choose_account,
    new_account,
    open_accounts_menu,
    rename_account,
)
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs, run_settings_menu
from pydantic_ai_pax.ui.menus.field_menu import SAVE_AND_CLOSE_DETAILS, FieldMenu, Runners, is_save_and_close
from pydantic_ai_pax.ui.menus.model_menu import ModelMenu, run_model_flow
from tests.pax.dialog_script import Back, Pick, ScriptedDialogs, Type, script_command_dialogs
from tests.pax.menu_script import Script, make_context, pick, typed
from tests.pax.test_plugin_menu import FakeMenu, unstyled

CODEX = json.dumps({'access_token': 'a', 'refresh_token': 'r', 'account_id': 'x'})


def recorder(seen: list[str]) -> Callable[[str], Awaitable[None]]:
    """An async callback that appends each value it is called with to `seen`."""

    async def record(value: str) -> None:
        seen.append(value)

    return record


def store_at(tmp_path: Path) -> SettingsStore:
    return SettingsStore(tmp_path / 'config.db')


async def signed(message: str = 'Signed in.') -> str:
    return message


def plugin_login(
    *, name: str = 'claude', profiles: bool = True, models: tuple[str, ...] = ('claude-code:opus',)
) -> PluginLogin:
    async def for_profile(profile: str) -> str:
        return f'Signed in as {profile}.'

    return PluginLogin(name=name, handler=signed, profile_handler=for_profile if profiles else None, models=models)


def test_the_store_keeps_order_labels_and_owners(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    for profile in (None, 'work', 'side'):
        store.add_account(StoredAccount(provider='openai-codex', profile=profile))
    store.add_account(StoredAccount(provider='claude-code', profile='work', plugin_login='claude'))
    # Adding a known account keeps its place and label.
    store.rename_account(provider='openai-codex', profile='work', label='Work laptop')
    store.add_account(StoredAccount(provider='openai-codex', profile='work'))
    assert [(row.provider, row.profile, row.label) for row in store.accounts()] == [
        ('claude-code', 'work', None),
        ('openai-codex', None, None),
        ('openai-codex', 'work', 'Work laptop'),
        ('openai-codex', 'side', None),
    ]
    store.move_account(provider='openai-codex', profile='side', offset=-5)  # clamped to the front
    store.move_account(provider='openai-codex', profile=None, offset=1)
    store.move_account(provider='openai-codex', profile='missing', offset=1)
    assert [row.profile for row in store.accounts() if row.provider == 'openai-codex'] == ['side', 'work', None]
    store.remove_account(provider='openai-codex', profile='work')
    store.rename_account(provider='openai-codex', profile=None, label=None)
    assert [row.profile for row in store.accounts()] == ['work', 'side', None]


def test_accounts_find_existing_logins_and_their_state(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    save_credentials(account='openai-codex', value=CODEX)
    save_credentials(account='openai-codex@work', value=CODEX)
    save_credentials(account='gateway/openai@team', value='{}')
    store.add_account(StoredAccount(provider='claude-code', profile='work', plugin_login='claude'))
    store.add_account(StoredAccount(provider='github-copilot', profile='gone'))
    found = {(item.provider, item.profile): item for item in accounts(store)}
    assert set(found) == {
        ('claude-code', 'work'),
        ('gateway/openai', 'team'),
        ('github-copilot', 'gone'),
        ('openai-codex', None),
        ('openai-codex', 'work'),
    }
    assert found['openai-codex', None].signed_in and found['openai-codex', None].name == 'default'
    assert found['openai-codex', 'work'].login == 'openai-codex@work'
    assert found['openai-codex', 'work'].model('gpt-6') == 'openai-codex@work:gpt-6'
    assert not found['github-copilot', 'gone'].signed_in
    # A plugin keeps its own tokens, so its accounts count as signed in.
    plugin = found['claude-code', 'work']
    assert plugin.signed_in and plugin.login == 'claude@work'
    assert [item.profile for item in pool(store, 'openai-codex')] == [None, 'work']
    assert pool(store, 'github-copilot') == []


def test_a_login_an_older_clai_kept_in_the_keyring_is_listed_and_pooled(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    save_credentials(account='openai-codex@work', value=CODEX)
    keyring.set_password('pydantic-clai2', 'openai-codex', CODEX)  # how Pax stored logins before files
    assert [item.login for item in accounts(store)] == ['openai-codex', 'openai-codex@work']
    assert [item.profile for item in pool(store, 'openai-codex')] == [None, 'work']
    assert keyring.get_password('pydantic-clai2', 'openai-codex') is None, 'it moved into its file'


def test_remember_and_sign_out(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    remember(store, login='claude', profile='work', plugin=plugin_login())
    remember(store, login='solo', profile=None, plugin=plugin_login(name='solo', models=()))
    save_credentials(account='openai-codex@work', value=CODEX)
    remember(store, login='openai-codex', profile='work')
    rows = {(row.provider, row.profile): row for row in store.accounts()}
    assert rows['claude-code', 'work'].plugin_login == 'claude'
    assert rows['solo', None].plugin_login == 'solo'  # no models: listed under its sign-in name
    by_login = {item.login: item for item in accounts(store)}
    assert sign_out(store, by_login['openai-codex@work']) == 'Signed out of openai-codex@work.'
    assert not has_credentials(account='openai-codex@work')
    assert 'its own logout' in sign_out(store, by_login['claude@work'])
    save_credentials(account='openai-codex@bad', value='{"token":')
    remember(store, login='openai-codex', profile='bad')
    bad = next(item for item in accounts(store) if item.login == 'openai-codex@bad')
    assert sign_out(store, bad) == 'Signed out of openai-codex@bad.'
    assert [item.login for item in accounts(store)] == ['solo']


def test_login_choices_group_and_describe_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    accounts_module._keyed_providers.cache_clear()  # pyright: ignore[reportPrivateUsage]

    def keyed(name: str) -> object:
        if name == 'mistral':
            raise ImportError('no SDK')
        return object() if name in ('openai', 'openrouter', 'anthropic') else None

    monkeypatch.setattr(key_profiles, 'keyed_provider', keyed)
    plugins = {'claude': plugin_login(), 'solo': plugin_login(name='solo', profiles=False, models=())}
    choices = login_choices(plugins)
    accounts_module._keyed_providers.cache_clear()  # pyright: ignore[reportPrivateUsage]
    assert [(choice.kind, choice.login, choice.provider) for choice in choices] == [
        ('subscription', 'openai-codex', 'openai-codex'),
        ('subscription', 'github-copilot', 'github-copilot'),
        ('subscription', 'claude-agent', 'claude-agent'),
        ('plugin', 'claude', 'claude-code'),
        ('plugin', 'solo', 'solo'),
        ('connection', 'openrouter', 'openrouter'),
        ('connection', 'openai-compatible', 'openai-compatible'),
        ('connection', 'anthropic-compatible', 'anthropic-compatible'),
        ('api key', 'anthropic', 'anthropic'),
        ('api key', 'openai', 'openai'),
    ]
    assert [choice.profiles for choice in choices[3:5]] == [True, False]
    assert not choices[-1].has_default and choices[0].has_default


async def test_login_records_accounts_it_signs_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = store_at(tmp_path)
    codex = CodexAuth(Console(file=io.StringIO()))
    script_command_dialogs(monkeypatch, [Type(text='sk-work'), Back()])
    assert (await login_command(['openai@work'], codex=codex, store=store)).startswith('openai@work connected')
    # A cancelled prompt saves nothing, so nothing is listed.
    cancelled = await login_command(['openai@side'], codex=codex, store=store)
    assert cancelled == 'Sign-in cancelled.'
    assert isinstance(cancelled, SignInCancelled)
    plugins = {'claude': plugin_login()}
    assert await login_command(['claude@work'], codex=codex, plugins=plugins, store=store) == 'Signed in as work.'
    assert await login_command(['claude'], codex=codex, plugins=plugins, store=store) == 'Signed in.'
    assert [item.login for item in accounts(store)] == ['claude@work', 'claude', 'openai@work']
    with pytest.raises(ValueError, match=r'openai-codex@\* means every openai-codex account'):
        await login_command(['openai-codex@*'], codex=codex, store=store)


def keyed_resolver(tmp_path: Path, *, store: SettingsStore | None = None) -> ModelResolver:
    def resolve_profile(name: str, profile: str) -> Model:
        return TestModel(custom_output_text=f'{profile} answered {name}')

    def resolve(name: str) -> Model:  # pragma: no cover -- only accounts with a profile run here
        return TestModel()

    providers = {'claude-code': ModelProvider(prefix='claude-code', resolve=resolve, resolve_profile=resolve_profile)}
    return ModelResolver(console=Console(file=io.StringIO()), plugins=lambda: providers, store=store)


async def test_all_accounts_fall_back_in_list_order(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    resolver = keyed_resolver(tmp_path, store=store)
    with pytest.raises(UserError, match=r'No claude-code account is signed in\. Add one with /accounts\.'):
        await resolver.resolve('claude-code@*:opus')
    with pytest.raises(UserError, match='No claude-code account'):
        await keyed_resolver(tmp_path).resolve('claude-code@*:opus')
    remember(store, login='claude', profile='work', plugin=plugin_login())
    single = await resolver.resolve('claude-code@*:opus')
    assert isinstance(single, TestModel) and single.custom_output_text == 'work answered opus'
    remember(store, login='claude', profile='side', plugin=plugin_login())
    store.move_account(provider='claude-code', profile='side', offset=-1)
    model = await resolver.resolve('claude-code@*:opus')
    assert isinstance(model, FallbackModel)
    assert [member.custom_output_text for member in model.models if isinstance(member, TestModel)] == [
        'side answered opus',
        'work answered opus',
    ]
    assert (await Agent(model).run('hi')).output == 'side answered opus'


def pooling_resolver(store: SettingsStore, pooled: Callable[[], bool]) -> ModelResolver:
    def resolve(name: str) -> Model:
        return TestModel(custom_output_text=f'default answered {name}')

    def resolve_profile(name: str, profile: str) -> Model:
        return TestModel(custom_output_text=f'{profile} answered {name}')

    providers = {'claude-code': ModelProvider(prefix='claude-code', resolve=resolve, resolve_profile=resolve_profile)}
    return ModelResolver(
        console=Console(file=io.StringIO()),
        plugins=lambda: providers,
        store=store,
        settings=lambda: Settings(pool_accounts=pooled()),
    )


def answers(model: Model | str | None) -> list[str | None]:
    members = model.models if isinstance(model, FallbackModel) else [model]
    return [member.custom_output_text for member in members if isinstance(member, TestModel)]


async def test_plain_names_pool_accounts_while_the_setting_is_on(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    pooled = True
    resolver = pooling_resolver(store, lambda: pooled)
    remember(store, login='claude', profile=None, plugin=plugin_login())
    # One signed-in account: the plain name runs on it alone.
    assert answers(await resolver.resolve('claude-code:opus')) == ['default answered opus']
    remember(store, login='claude', profile='work', plugin=plugin_login())
    store.move_account(provider='claude-code', profile='work', offset=-1)
    model = await resolver.resolve('claude-code:opus')
    assert isinstance(model, FallbackModel)
    assert answers(model) == ['work answered opus', 'default answered opus']
    assert (await Agent(model).run('hi')).output == 'work answered opus'
    # `@default` and a named profile each pin one account; `@*` still pools.
    assert answers(await resolver.resolve('claude-code@default:opus')) == ['default answered opus']
    assert answers(await resolver.resolve('claude-code@work:opus')) == ['work answered opus']
    assert len(answers(await resolver.resolve('claude-code@*:opus'))) == 2
    # A provider without accounts, or a name without a provider, is left as it was.
    assert await resolver.resolve('openai:gpt-5') == 'openai:gpt-5'
    assert await resolver.resolve('openai@default:gpt-5') == 'openai:gpt-5'
    assert await resolver.resolve('test') == 'test'
    pooled = False
    assert answers(await resolver.resolve('claude-code:opus')) == ['default answered opus']
    with pytest.raises(UserError, match=r'claude-code@Work:opus: Profile .Work. must be'):
        await resolver.resolve('claude-code@Work:opus')


async def test_a_pool_skips_a_plugin_account_whose_sign_in_is_gone(tmp_path: Path) -> None:
    # A plugin keeps its own tokens, so `/accounts` lists `work` after they are gone; only building its model tells.
    built: list[str] = []
    signed_in = True

    def resolve(name: str) -> Model:
        if not signed_in:
            raise UserError('Sign in to Claude Code first: /login claude-code.')
        built.append(name)
        return TestModel(custom_output_text=f'default answered {name}')

    def resolve_profile(name: str, profile: str) -> Model:
        raise UserError(f'Sign in to Claude Code first: /login claude-code@{profile}.')

    providers = {'claude-code': ModelProvider(prefix='claude-code', resolve=resolve, resolve_profile=resolve_profile)}
    store = store_at(tmp_path)
    resolver = ModelResolver(
        console=Console(file=io.StringIO()),
        plugins=lambda: providers,
        store=store,
        settings=lambda: Settings(pool_accounts=True),
    )
    remember(store, login='claude', profile=None, plugin=plugin_login())
    remember(store, login='claude', profile='work', plugin=plugin_login())
    store.move_account(provider='claude-code', profile='work', offset=-1)
    # The pool had two accounts, so the one left still runs plain names, pinned.
    assert await resolver.expand('claude-code:opus') == ['claude-code@default:opus']
    assert await resolver.expand('claude-code@*:opus') == ['claude-code@default:opus']
    built.clear()
    assert answers(await resolver.resolve('claude-code:opus')) == ['default answered opus']
    assert built == ['opus']  # The model built to check the account is the one that runs.
    # Naming the account still says how to sign in to it.
    with pytest.raises(UserError, match='/login claude-code@work'):
        await resolver.resolve('claude-code@work:opus')
    # With every account signed out, the pool says how to sign in again rather than falling back.
    signed_in = False
    for name in ('claude-code:opus', 'claude-code@*:opus'):
        with pytest.raises(UserError, match='/login claude-code@work'):
            await resolver.resolve(name)


async def test_set_accounts_pool_applies_to_the_next_run(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    store.plugins_dir.mkdir(parents=True)
    (store.plugins_dir / 'claude_pool.py').write_text("""
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.plugins import ModelProvider, Plugin


def resolve(name):
    return TestModel(custom_output_text='default')


def resolve_profile(name, profile):
    return TestModel(custom_output_text=profile)


class ClaudePool(Plugin):
    def get_model_providers(self):
        return (ModelProvider(prefix='claude-code', resolve=resolve, resolve_profile=resolve_profile),)
""")
    remember(store, login='claude', profile=None, plugin=plugin_login())
    remember(store, login='claude', profile='work', plugin=plugin_login())
    shell = create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=store.load(),
        store=store,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    await shell.loader.load_all()
    shell.session.model = 'claude-code:opus'
    # The running turn keeps the model it bound, so `/accounts` opens at once instead of queueing.
    assert shell.commands.runs_during_turn('/accounts')
    try:
        assert answers(await shell.session.resolved_model()) == ['default']
        assert shell.context.set_setting(['accounts.pool', 'true']) == 'Saved accounts.pool. Applied.'
        assert answers(await shell.session.resolved_model()) == ['default', 'work']
        assert store.load().pool_accounts is True
    finally:
        await shell.loader.disable('claude_pool')


def test_menu_rows_details_and_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = store_at(tmp_path)
    menu = AccountsMenu(store)
    rows = menu.items()
    assert [row.label for row in rows[:2]] == ['No accounts yet. Add one below.', '+ Add an account...']
    assert is_save_and_close(rows[-1])
    assert 'Sign in to another account.' in menu.details(rows[1])
    assert menu.details(rows[-1]) == SAVE_AND_CLOSE_DETAILS
    save_credentials(account='openai-codex', value=CODEX)
    save_credentials(account='openai-codex@work', value=CODEX)
    remember(store, login='claude', profile='work', plugin=plugin_login())
    store.add_account(StoredAccount(provider='claude-code', profile='old'))
    rows = menu.items()
    assert [row.label for row in rows] == [
        'claude-code',
        '  ● work',
        '  ○ old',
        'openai-codex',
        '  ● default',
        '  ● work',
        '+ Add an account...',
        'Save & close',
    ]
    assert rows[0].disabled and rows[1].description == 'claude@work'
    assert menu.details(rows[0]) == ''  # a heading has nothing to explain
    assert 'Its plugin keeps the sign-in.' in menu.details(rows[1])
    assert 'signed out: Enter signs in (claude-code@old)' in menu.details(rows[2])
    default = menu.details(rows[4])
    assert 'use      openai-codex@default:MODEL' in default and 'this one is number 1.' in default
    monkeypatch.setattr(accounts_menu, 'terminal_size', lambda: (60, 20))
    menu.notice = 'A long notice that wraps across the narrow details pane so it can be read.'
    wrapped = menu.details(rows[4]).split('\n\n')[-1].splitlines()
    assert len(wrapped) > 1 and max(map(len, wrapped)) <= 20 and ' '.join(wrapped) == menu.notice
    menu.notice = None

    fake = FakeMenu()
    work = rows[5]
    assert isinstance(menu.add(fake, work).item, MenuItem)
    for action in (menu.rename, menu.sign_out):
        result = action(fake, work)
        assert result is not None and result.item is not None
    assert menu.rename(fake, rows[0]) is None and menu.sign_out(fake, rows[0]) is None
    menu.move_up(fake, rows[0])  # a heading does not move
    menu.move_down(fake, work)  # already last: nothing moves
    assert fake.redraws == [] and menu._pending == []  # pyright: ignore[reportPrivateUsage]
    menu.move_up(fake, work)
    assert [row.profile for row in store.accounts() if row.provider == 'openai-codex'] == ['work', None]
    assert len(fake.redraws) == 1 and menu.read_key() == Key.UP


def run_keys(
    menu: AccountsMenu, keys: Sequence[str], *, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[MenuResult, list[str]]:
    frames: list[str] = []
    inputs = iter(keys)

    def read_key() -> str:
        frames.append(unstyled(capsys.readouterr().out) or (frames[-1] if frames else ''))
        return next(inputs)

    monkeypatch.setattr(accounts_menu, 'menu_key', read_key)
    return menu.build().run(), frames


def test_the_cursor_follows_a_moved_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_at(tmp_path)
    for profile in ('a', 'b', 'c'):
        save_credentials(account=f'openai-codex@{profile}', value=CODEX)
    menu = AccountsMenu(store)
    menu.focus = 'openai-codex@a'
    result, _ = run_keys(menu, [']', ']', Key.ENTER], monkeypatch=monkeypatch, capsys=capsys)
    assert result.item is not None and isinstance(result.item.value, Account)
    assert result.item.value.login == 'openai-codex@a'
    assert [row.profile for row in store.accounts()] == ['b', 'c', 'a']


def menu_script(lists: list[MenuResult], *, choices: Sequence[MenuResult] = (), texts: Sequence[str] = ()) -> Script:
    return Script(lists=lists, choices=list(choices), texts=[typed(text) for text in texts])


async def test_open_accounts_menu_adds_signs_in_renames_and_signs_out(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    save_credentials(account='openai-codex', value=CODEX)
    logins: list[list[str]] = []
    forgotten: list[str] = []

    async def login(args: list[str]) -> str:
        logins.append(args)
        if args == ['openai-codex@broken']:
            raise UserError('Codex login timed out.')
        save_credentials(account=args[0], value=CODEX)
        remember(store, login='openai-codex', profile=args[0].partition('@')[2] or None)
        return f'Signed in as {args[0]}.'

    default = next(item for item in accounts(store) if item.profile is None)
    script = menu_script(
        [
            pick('add'),  # the provider list: a name is suggested, and kept
            pick(default),  # Enter on an account signs in again
            pick('add'),
            MenuResult(item=MenuItem('rename', value=accounts_menu._Rename(default))),  # pyright: ignore[reportPrivateUsage]
            MenuResult(item=MenuItem('sign out', value=accounts_menu._SignOut(default))),  # pyright: ignore[reportPrivateUsage]
            MenuResult(item=MenuItem('sign out', value=accounts_menu._SignOut(default))),  # pyright: ignore[reportPrivateUsage]
            pick('add'),
            MenuResult(cancelled=True),
        ],
        choices=[
            pick('openai-codex'),
            pick('openai-codex'),
            pick(False),
            pick(True),
            MenuResult(cancelled=True),  # the provider list closes without a choice
        ],
        texts=['account-2', 'broken', 'Personal'],
    )
    assert await rename_account(store, default, ScriptedDialogs([Back()])) == ''
    result = await open_accounts_menu(
        store, login=login, plugins=dict, forget=recorder(forgotten), runners=script.runners
    )
    assert logins == [['openai-codex@account-2'], ['openai-codex'], ['openai-codex@broken']]
    assert result.splitlines() == [
        'Signed in as openai-codex@account-2.',
        'Signed in as openai-codex.',
        'Codex login timed out.',
        'Signed out of openai-codex.',
    ]
    assert forgotten == ['openai-codex']
    assert [row.label for row in store.accounts()] == [None]  # renamed, then signed out
    assert [item.login for item in accounts(store)] == ['openai-codex@account-2']


async def test_open_accounts_menu_reports_an_account_it_cannot_add(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    remember(store, login='solo', profile=None, plugin=plugin_login(name='solo', profiles=False, models=()))

    async def login(args: list[str]) -> str:
        raise AssertionError('nothing to sign in')  # pragma: no cover

    script = menu_script([pick('add'), MenuResult(cancelled=True)], choices=[pick('solo')])
    plugins = {'solo': plugin_login(name='solo', profiles=False, models=())}
    assert await open_accounts_menu(
        store, login=login, plugins=lambda: plugins, forget=recorder([]), runners=script.runners
    ) == ('No changes.')


async def test_new_account_names_and_defaults(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    openai = LoginChoice(login='openai', provider='openai', kind='api key', profiles=True)
    # No default account yet: sign in to it, with no name to type.
    assert await new_account(store, {}, ScriptedDialogs([Pick(value='openai-codex')])) == 'openai-codex'
    save_credentials(account='openai-codex', value=CODEX)
    save_credentials(account='openai-codex@account-2', value=CODEX)
    dialogs = ScriptedDialogs([Pick(value='openai-codex'), Type(text='  account-3 ')])
    assert await new_account(store, {}, dialogs) == 'openai-codex@account-3'
    assert dialogs.asked[1].initial == 'account-3', 'the first free name is suggested'
    # An API-key provider's default is the environment, so its first account gets a name.
    assert await new_account(store, {}, ScriptedDialogs([Pick(value='openai'), Type(text='team')])) == 'openai@team'
    assert await new_account(store, {}, ScriptedDialogs([Pick(value='openai'), Back()])) is None
    assert await new_account(store, {}, ScriptedDialogs([Back()])) is None
    # The terminal checks the name as it is typed; one that slips past is still refused.
    typed_bad = Script(lists=[], choices=[pick('openai')], texts=[typed('Bad')])
    with pytest.raises(ValueError, match='lowercase'):
        await new_account(store, {}, TerminalDialogs(typed_bad.runners))
    problem = accounts_menu._name_problem  # pyright: ignore[reportPrivateUsage]
    assert problem('account-2', {'account-2'}) == 'account-2 is already an account here.'
    assert problem('Bad', set()) is not None and 'lowercase' in str(problem('Bad', set()))
    assert problem('default', set()) == 'default is the account without a name.'
    assert problem('work', set()) is None
    details = accounts_menu._choice_details  # pyright: ignore[reportPrivateUsage]
    assert details(openai) == (
        'API key. Asks for a key or a /keys entry. Other settings come from the environment. '
        'Models run as openai@NAME:MODEL.'
    )


def test_choose_account(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    assert choose_account(store, 'openai-codex:gpt-6', menu_script([]).runners) == 'openai-codex:gpt-6'
    save_credentials(account='openai-codex', value=CODEX)
    assert choose_account(store, 'openai-codex:gpt-6', menu_script([]).runners) == 'openai-codex:gpt-6'
    save_credentials(account='openai-codex@work', value=CODEX)
    assert choose_account(store, 'openai-codex@work:gpt-6', menu_script([]).runners) == 'openai-codex@work:gpt-6'
    every = pick('openai-codex@*:gpt-6')
    assert choose_account(store, 'openai-codex:gpt-6', menu_script([], choices=[every]).runners) == (
        'openai-codex@*:gpt-6'
    )
    cancelled = menu_script([], choices=[MenuResult(cancelled=True)])
    assert choose_account(store, 'openai-codex:gpt-6', cancelled.runners) is None
    # One named API-key account: the environment's default is offered too, but not all accounts.
    save_credentials(account='openai@team', value='{}')
    shown: list[list[tuple[str, object]]] = []

    def run_choice(menu: object) -> MenuResult:
        assert isinstance(menu, accounts_menu.Menu)
        shown.append([(row.label, row.value) for row in menu._items])  # pyright: ignore[reportPrivateUsage]
        return pick('openai@default:gpt-5')

    runners = Runners(run_list=menu_script([]).run_list, run_choice=run_choice)
    assert choose_account(store, 'openai:gpt-5', runners) == 'openai@default:gpt-5'
    # Picked accounts are pinned, so pooling plain names does not spread them over the others.
    assert shown == [[('default', 'openai@default:gpt-5'), ('team  (openai@team)', 'openai@team:gpt-5')]]
    assert choose_account(store, 'openai-codex:gpt-6', runners) == 'openai@default:gpt-5'
    assert shown[1][0] == ('default  (openai-codex)', 'openai-codex@default:gpt-6')


def test_model_add_asks_which_account(tmp_path: Path) -> None:
    context, applied = make_context(tmp_path)
    save_credentials(account='openai-codex', value=CODEX)
    save_credentials(account='openai-codex@work', value=CODEX)
    script = Script(
        lists=[pick('openai-codex'), pick('openai-codex:gpt-6-astra'), pick('openai-codex:gpt-6-astra')],
        choices=[MenuResult(cancelled=True), pick('openai-codex@*:gpt-6-astra')],
        texts=[],
    )
    run_model_flow(ModelMenu(context), script.runners)
    # Esc on the account question returns to the models; the second pick runs on every account.
    assert context.settings.model == 'openai-codex@*:gpt-6-astra' and applied == ['model']


def test_a_failed_pool_lists_why_each_account_failed() -> None:
    long_body = 'x' * 500
    group = FallbackExceptionGroup(
        'All models from FallbackModel failed',
        [ModelHTTPError(429, 'gpt-6', body='usage limit'), ModelHTTPError(401, 'gpt-6', body=long_body)],
    )
    lines = error_message(group).splitlines()
    assert lines[0] == 'All models from FallbackModel failed (2 sub-exceptions)'
    assert lines[1].startswith('  1. ModelHTTPError: status_code: 429') and 'usage limit' in lines[1]
    assert lines[2].endswith('...') and len(lines[2]) < 230


async def test_accounts_command_opens_the_menu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = store_at(tmp_path)
    resolver = keyed_resolver(tmp_path, store=store)
    seen: list[SettingsStore] = []

    async def opened(store: SettingsStore, **kwargs: object) -> str:
        seen.append(store)
        return 'No changes.'

    monkeypatch.setattr(accounts_menu, 'open_accounts_menu', opened)
    assert await resolver.accounts([]) == 'No changes.'
    assert seen == [store]
    with pytest.raises(ValueError, match='Usage: /accounts'):
        await resolver.accounts(['list'])


async def test_signing_out_drops_the_cached_codex_provider() -> None:
    auth = CodexAuth(Console(file=io.StringIO()))
    work = (await auth.model('openai-codex@work:gpt-6')).provider
    await auth.forget('openai-codex@work')
    await auth.forget('openai-codex@never')
    assert (await auth.model('openai-codex@work:gpt-6')).provider is not work


async def test_signing_out_closes_the_dropped_codex_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider a running turn still has entered closes when that turn exits.

    Not a VCR test: provider HTTP client cleanup is internal resource lifecycle with no wire exchange.
    """
    # Bypass `track_httpx_clients`' per-test client cache so each provider gets its own distinct HTTP client.
    monkeypatch.setattr('pydantic_ai.providers._oauth_provider.create_async_httpx2_client', httpx2.AsyncClient)
    async with CodexProviderHold({}) as codex:
        auth = CodexAuth(Console(file=io.StringIO()), providers=codex.providers, hold=codex.hold, release=codex.release)
        turn = await auth.model('openai-codex@work:gpt-6')
        held = auth.account_provider('openai-codex@work').client
        unheld = auth.account_provider('openai-codex@work', 'https://codex.example').client
        kept = (await auth.hold_provider(auth.account_provider('openai-codex'))).client
        async with turn:
            await auth.forget('openai-codex@work')
            assert not held.is_closed()
            assert unheld.is_closed()
        assert held.is_closed()
        # Signed out between being cached and being held, so there is nothing left to hold it for.
        late = auth.account_provider('openai-codex@work')
        await auth.forget('openai-codex@work')
        assert (await auth.hold_provider(late)).client.is_closed()
        assert not kept.is_closed()
    assert kept.is_closed()


async def test_concurrent_sign_outs_release_each_codex_provider_once() -> None:
    """Not a VCR test: two sign-outs racing over the shared provider cache send no requests."""
    released: list[OpenAICodexProvider] = []

    async def release(provider: OpenAICodexProvider) -> None:
        await anyio.lowlevel.checkpoint()
        released.append(provider)

    auth = CodexAuth(Console(file=io.StringIO()), release=release)
    dropped = [
        auth.account_provider('openai-codex@work'),
        auth.account_provider('openai-codex@work', 'https://codex.example'),
    ]
    async with anyio.create_task_group() as signing_out:
        signing_out.start_soon(auth.forget, 'openai-codex@work')
        signing_out.start_soon(auth.forget, 'openai-codex@work')
    assert released == dropped


async def test_a_chain_can_pool_accounts_before_another_provider(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    remember(store, login='claude', profile='work', plugin=plugin_login())
    remember(store, login='claude', profile='side', plugin=plugin_login())
    store.save_chain(name='best', models=['claude-code@*:opus', 'test'])
    resolver = keyed_resolver(tmp_path, store=store)
    assert await resolver.expand('chain:best') == ['claude-code@work:opus', 'claude-code@side:opus', 'test']
    model = await resolver.resolve('chain:best')
    assert isinstance(model, FallbackModel)
    assert answers(model) == ['work answered opus', 'side answered opus', None]
    assert (await Agent(model).run('hi')).output == 'work answered opus'


LISTED = Settings.model_validate(
    {
        'accounts': [
            {'account': 'openai-codex@work', 'label': 'Work'},
            {'account': 'openai-codex@default', 'settings': {'max_tokens': 7}},
            {'account': 'openai-codex@lab'},
        ]
    }
)


def test_listed_accounts_are_validated() -> None:
    assert LISTED.accounts[1].account == 'openai-codex' and LISTED.accounts[1].profile is None
    assert LISTED.accounts[0].provider == 'openai-codex' and LISTED.accounts[0].profile == 'work'
    # Keys a newer Pax adds are ignored, so a shared file still loads.
    later = Settings.model_validate(
        {'accounts': [{'account': 'openai', 'threshold': 0.8, 'settings': {'max_tokens': 5, 'future_field': 1}}]}
    )
    assert later.accounts[0].account == 'openai'
    assert account_settings(later.accounts, 'openai:gpt-5') == {'max_tokens': 5, 'future_field': 1}
    assert Settings.model_validate({'accounts': [{'account': 'openai', 'settings': {}}]}).accounts[0].settings == {}
    for bad, message in [
        ({'account': 'openai@*'}, 'name one account'),
        ({'account': 'openai@Work'}, 'Profile'),
        ({'account': 'openai:gpt-5'}, 'name one account'),
        ({'account': 'mcp\\tools'}, 'name one account'),
        ({'account': '../keys'}, 'name one account'),
        ({'account': 'openai', 'label': 'bad\x1b[2J'}, 'printable'),
        ({'account': 'openai', 'settings': {'api_key': 'KEY'}}, 'Set api_key in /model settings'),
        ({'account': 'openai', 'settings': {'custom_params': 'x', 'base_url': 'x'}}, 'Set base_url, custom_params in'),
        ({'account': 'openai', 'settings': {'max_tokens': 'many'}}, 'max_tokens'),
    ]:
        with pytest.raises(ValidationError, match=message):
            Settings.model_validate({'accounts': [bad]})
    with pytest.raises(ValidationError, match='listed more than once: openai'):
        Settings.model_validate({'accounts': [{'account': 'openai'}, {'account': 'openai@default'}]})


def test_listed_accounts_come_first_and_alone_make_the_pool(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    for profile in ('home', 'work'):
        save_credentials(account=f'openai-codex@{profile}', value=CODEX)
    save_credentials(account='openai-codex', value=CODEX)
    store.add_account(StoredAccount(provider='openai-codex', profile=None))
    store.rename_account(provider='openai-codex', profile=None, label='Mine')
    store.add_account(StoredAccount(provider='claude-code', profile=None, plugin_login='claude'))
    found = accounts(store, LISTED.accounts)
    assert [(item.provider, item.profile, item.name, item.listed, item.signed_in) for item in found] == [
        ('claude-code', None, 'default', False, True),
        ('openai-codex', 'work', 'Work', True, True),
        ('openai-codex', None, 'Mine', True, True),
        ('openai-codex', 'lab', 'lab', True, False),
        ('openai-codex', 'home', 'home', False, True),
    ]
    assert [item.profile for item in pool(store, 'openai-codex', LISTED.accounts)] == ['work', None]
    assert [item.profile for item in pool(store, 'openai-codex')] == [None, 'home', 'work']
    # Listing never saves: without the setting, the saved order is back.
    assert [row.profile for row in store.accounts() if row.provider == 'openai-codex'] == [None, 'home', 'work']
    assert [option.value for option in account_options(store, 'openai-codex:gpt-6', LISTED.accounts)] == [
        'openai-codex@work:gpt-6',
        'openai-codex@default:gpt-6',
        'openai-codex@home:gpt-6',
        'openai-codex@*:gpt-6',
    ]


def test_the_menu_keeps_listed_accounts_in_place(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    for name in ('openai-codex', 'openai-codex@home', 'openai-codex@work'):
        save_credentials(account=name, value=CODEX)
    menu = AccountsMenu(store, listed=LISTED.accounts)
    rows = {row.description: row for row in menu.items() if row.description}
    fake = FakeMenu()
    menu.move_up(fake, rows['openai-codex@lab'])
    assert menu.notice == 'Its place comes from the accounts.list setting.' and fake.redraws
    menu.notice = None
    assert 'this one is number 1.' in menu.details(rows['openai-codex@work'])
    assert '@*:MODEL skips it: accounts.list lists the ones it tries.' in menu.details(rows['openai-codex@home'])
    # `[` and `]` move unlisted accounts among themselves, past the listed ones' places.
    save_credentials(account='openai-codex@side', value=CODEX)
    rows = {row.description: row for row in menu.items() if row.description}
    menu.move_up(fake, rows['openai-codex@home'])  # already the first unlisted account
    menu.move_down(fake, rows['openai-codex@home'])
    assert [row.description for row in menu.items() if row.description] == [
        'openai-codex@work',
        'openai-codex',
        'openai-codex@lab',
        'openai-codex@side',
        'openai-codex@home',
    ]
    assert menu.read_key() == Key.DOWN
    assert [row.profile for row in store.accounts()] == [None, 'side', 'work', 'home']
    store.move_account(provider='openai-codex', profile='home', offset=-1, fixed=['work', None])
    assert [row.profile for row in store.accounts()] == [None, 'home', 'work', 'side']


def test_a_listed_plugin_account_signs_in_through_its_plugin(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    listed = Settings.model_validate({'accounts': [{'account': 'claude-code@work'}]}).accounts
    (item,) = accounts(store, listed)
    assert not item.signed_in and item.login == 'claude-code@work'
    assert login_target(item, {'claude': plugin_login()}) == 'claude@work'
    remember(store, login='claude', profile='work', plugin=plugin_login())
    (item,) = accounts(store, listed)
    assert item.signed_in and login_target(item, {}) == 'claude@work'


def test_account_settings_are_for_one_account() -> None:
    assert account_settings(LISTED.accounts, 'openai-codex:gpt-6') == {'max_tokens': 7}
    assert account_settings(LISTED.accounts, 'openai-codex@default:gpt-6') == {'max_tokens': 7}
    for model in ('openai-codex@*:gpt-6', 'openai-codex@work:gpt-6', 'chain:team', 'openai@BAD:x', 'gpt-6'):
        assert account_settings(LISTED.accounts, model) == {}


def test_a_listed_account_pax_has_no_record_of_is_left_alone(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    save_credentials(account='mcp-tools', value='{}')
    listed = Settings.model_validate({'accounts': [{'account': 'mcp-tools'}]}).accounts
    (item,) = accounts(store, listed)
    assert not item.signed_in
    assert sign_out(store, item) == 'mcp-tools is only listed in accounts.list; there is nothing to sign out of.'
    assert has_credentials(account='mcp-tools')
    # A stored account whose credentials are gone still leaves the list.
    store.add_account(StoredAccount(provider='openai', profile='gone'))
    (gone,) = [item for item in accounts(store) if item.profile == 'gone']
    assert not gone.signed_in and sign_out(store, gone) == 'Signed out of openai@gone.'
    assert all(row.profile != 'gone' for row in store.accounts())


async def test_listed_accounts_set_the_pool_and_its_order(tmp_path: Path) -> None:
    def resolve_profile(name: str, profile: str) -> Model:
        return TestModel(custom_output_text=f'{profile} answered {name}')

    providers = {
        'claude-code': ModelProvider(
            prefix='claude-code', resolve=lambda name: TestModel(), resolve_profile=resolve_profile
        )
    }
    store = store_at(tmp_path)
    for profile in ('work', 'side', 'home'):
        remember(store, login='claude', profile=profile, plugin=plugin_login())
    settings = Settings.model_validate(
        {
            'accounts': [{'account': 'claude-code@home'}, {'account': 'claude-code@work'}],
            'chains': {'team': ['claude-code@*:opus', 'claude-code@side:haiku']},
        }
    )
    resolver = ModelResolver(
        console=Console(file=io.StringIO()), plugins=lambda: providers, store=store, settings=lambda: settings
    )
    assert answers(await resolver.resolve('claude-code@*:opus')) == ['home answered opus', 'work answered opus']
    # `accounts.pool` keeps to the listed accounts, even with one signed in, and never falls back to another.
    settings = settings.model_copy(update={'pool_accounts': True})
    assert answers(await resolver.resolve('claude-code:opus')) == ['home answered opus', 'work answered opus']
    store.remove_account(provider='claude-code', profile='work')
    assert answers(await resolver.resolve('claude-code:opus')) == ['home answered opus']
    store.remove_account(provider='claude-code', profile='home')
    with pytest.raises(UserError, match='No claude-code account is signed in'):
        await resolver.resolve('claude-code:opus')
    settings = settings.model_copy(update={'pool_accounts': False})
    assert await resolver.expand('claude-code:opus') == ['claude-code:opus']
    store.add_account(StoredAccount(provider='claude-code', profile='home', plugin_login='claude'))
    store.add_account(StoredAccount(provider='claude-code', profile='work', plugin_login='claude'))
    model = await resolver.resolve('chain:team')
    assert isinstance(model, FallbackModel)
    assert answers(model) == ['home answered opus', 'work answered opus', 'side answered haiku']


def test_account_settings_sit_beneath_each_models_own(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.settings = Settings.model_validate(
        {
            'accounts': [
                {'account': 'openai@work', 'settings': {'max_tokens': 7, 'temperature': 0.5}},
                {'account': 'openai@home', 'settings': {'max_tokens': 9}},
            ]
        }
    )
    context.store.save_model_settings('openai@work:gpt-5', {'temperature': 0.2})
    applied = context.model_settings('openai@work:gpt-5')
    assert applied is not None and applied.get('max_tokens') == 7 and applied.get('temperature') == 0.2
    assert context.live_model_overrides('openai@work:gpt-5')(None) == {'temperature': 0.2}
    own = context.model_defaults('openai@work:gpt-5')('openai@work:gpt-5')
    assert own is not None and own.get('max_tokens') == 7 and 'temperature' not in own
    # A chain's or pool's models each get their own account's settings beneath the selection's.
    chain = context.model_defaults('chain:team')
    work, home = chain('openai@work:gpt-5'), chain('openai@home:gpt-5')
    assert work is not None and work.get('max_tokens') == 7 and work.get('temperature') == 0.5
    assert home is not None and home.get('max_tokens') == 9
    assert context.account_settings('openai@*:gpt-5') == {}
    # An account's tier picks a Codex model's speed, as the model's own saved tier does.
    context.settings = Settings.model_validate(
        {'accounts': [{'account': 'openai-codex', 'settings': {'service_tier': 'default'}}]}
    )
    codex = context.model_defaults('openai-codex:gpt-6-astra')('openai-codex:gpt-6-astra')
    assert codex is not None and codex.get('openai_service_tier') != 'ultrafast'


async def test_a_listed_keyed_default_account_uses_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = store_at(tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    save_credentials(account='openai@team', value='{}')
    settings = Settings.model_validate(
        {'accounts': [{'account': 'openai', 'settings': {'max_tokens': 32000}}, {'account': 'openai@team'}]}
    )
    default, team = accounts(store, settings.accounts)
    assert default.signed_in and default.profile is None and team.signed_in
    assert [item.profile for item in pool(store, 'openai', settings.accounts)] == [None, 'team']
    assert [option.value for option in account_options(store, 'openai:gpt-5', settings.accounts)] == [
        'openai@default:gpt-5',
        'openai@team:gpt-5',
        'openai@*:gpt-5',
    ]
    resolver = ModelResolver(
        console=Console(file=io.StringIO()),
        store=store,
        settings=lambda: settings.model_copy(update={'pool_accounts': True}),
    )
    assert await resolver.expand('openai:gpt-5') == ['openai@default:gpt-5', 'openai@team:gpt-5']
    # Without the key in the environment, the default account is signed out and the pool skips it.
    monkeypatch.delenv('OPENAI_API_KEY')
    assert [item.signed_in for item in accounts(store, settings.accounts)] == [False, True]
    assert await resolver.expand('openai:gpt-5') == ['openai@team:gpt-5']
    # Only `PROVIDER_API_KEY` is read: an SDK credential chain, as Bedrock's, is never built to draw a row.
    monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'id')
    monkeypatch.setattr('pydantic_ai.providers.infer_provider', None)
    others = Settings.model_validate({'accounts': [{'account': 'bedrock'}, {'account': 'not-a-provider'}]}).accounts
    assert [item.signed_in for item in accounts(store, others) if item.listed] == [False, False]
    # Each provider's own variable counts, such as Cohere's `CO_API_KEY`.
    monkeypatch.setenv('CO_API_KEY', 'co')
    cohere = Settings.model_validate({'accounts': [{'account': 'cohere'}]}).accounts
    assert [item.signed_in for item in accounts(store, cohere) if item.listed] == [True]
    # A login alias names the account it signs in to, so it is never a second one.
    alias = Settings.model_validate({'accounts': [{'account': 'codex@work'}]}).accounts
    assert alias[0].account == 'openai-codex@work'
    with pytest.raises(ValidationError, match='listed more than once: openai-codex@work'):
        Settings.model_validate({'accounts': [{'account': 'codex@work'}, {'account': 'openai-codex@work'}]})


def test_a_gateway_default_account_uses_a_logfire_key_on_gateway_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = store_at(tmp_path)
    for name in (
        'PYDANTIC_AI_GATEWAY_API_KEY',
        'PAIG_API_KEY',
        'PYDANTIC_AI_GATEWAY_BASE_URL',
        'PAIG_BASE_URL',
        'LOGFIRE_BASE_URL',
    ):
        monkeypatch.delenv(name, raising=False)
    save_credentials(account='gateway/openai@team', value='{}')
    settings = Settings.model_validate(
        {'accounts': [{'account': 'gateway/openai'}, {'account': 'gateway/openai@team'}]}
    )
    # A regional `LOGFIRE_API_KEY` signs the default account in, as `gateway_provider()` reads it.
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_secret')
    assert [item.signed_in for item in accounts(store, settings.accounts)] == [True, True]
    assert [item.profile for item in pool(store, 'gateway/openai', settings.accounts)] == [None, 'team']
    # With a custom Gateway base URL that key does not count, so the default account is signed out and skipped.
    monkeypatch.setenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://proxy.example.com')
    assert [item.signed_in for item in accounts(store, settings.accounts)] == [False, True]
    assert [item.profile for item in pool(store, 'gateway/openai', settings.accounts)] == ['team']
    # With the marker that a dotenv LOGFIRE_BASE_URL was ignored, that file's LOGFIRE_API_KEY does not count:
    # the default account is signed out and the pool skips it, with no custom base URL involved.
    monkeypatch.delenv('PYDANTIC_AI_GATEWAY_BASE_URL')
    monkeypatch.setenv('PAX_DOTENV_IGNORED_LOGFIRE_BASE_URL', '1')
    assert [item.signed_in for item in accounts(store, settings.accounts)] == [False, True]
    assert [item.profile for item in pool(store, 'gateway/openai', settings.accounts)] == ['team']
    monkeypatch.delenv('PAX_DOTENV_IGNORED_LOGFIRE_BASE_URL')
    # An unknown `gateway/` provider is never signed in from the environment, usable key or not.
    unknown = Settings.model_validate({'accounts': [{'account': 'gateway/not-a-provider'}]}).accounts
    assert [item.signed_in for item in accounts(store, unknown) if item.listed] == [False]


def test_the_accounts_menu_follows_accounts_added_while_it_is_open(tmp_path: Path) -> None:
    async def sign_in(target: str, dialogs: Dialogs) -> str:
        raise AssertionError(target)  # pragma: no cover

    menu = accounts_settings_menu(store_at(tmp_path), sign_in=sign_in, plugins=dict, forget=recorder([]))
    save_credentials(account='openai-codex@late', value=CODEX)
    assert 'openai-codex@late' in menu.actions
    assert set(menu.actions) == {row.key for row in menu.source.rows()}


async def test_resetting_an_account_is_refused_and_keeps_it(tmp_path: Path) -> None:
    save_credentials(account='openai-codex@work', value=CODEX)

    async def sign_in(target: str, dialogs: Dialogs) -> str:
        raise AssertionError(target)  # pragma: no cover

    menu = accounts_settings_menu(store_at(tmp_path), sign_in=sign_in, plugins=dict, forget=recorder([]))
    row = MenuItem('openai-codex@work', value='openai-codex@work')
    script = Script(
        lists=[FieldMenu(menu.source, searchable=False).reset_marker(object(), row), MenuResult(cancelled=True)],
        choices=[],
        texts=[],
    )
    assert await run_settings_menu(menu, script.runners) == ['Choose the account to sign out of it.']
    assert has_credentials(account='openai-codex@work')


async def test_a_listed_account_is_never_offered_a_move(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    for name in ('openai-codex@work', 'openai-codex@home', 'openai-codex@side'):
        save_credentials(account=name, value=CODEX)

    async def sign_in(target: str, dialogs: Dialogs) -> str:
        raise AssertionError(target)  # pragma: no cover

    menu = accounts_settings_menu(store, sign_in=sign_in, plugins=dict, forget=recorder([]), listed=LISTED.accounts)
    offered: dict[str, list[str]] = {}
    for key in ('openai-codex@work', 'openai-codex@home'):
        dialogs = ScriptedDialogs([Back()])
        assert await menu.actions[key](dialogs) == []
        offered[key] = [option.value for option in dialogs.asked[0].options]
    assert offered == {
        'openai-codex@work': ['sign-in', 'rename', 'sign-out'],
        'openai-codex@home': ['sign-in', 'rename', 'later', 'sign-out'],
    }

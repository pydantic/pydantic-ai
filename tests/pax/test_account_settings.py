"""The `accounts.list` and `models.chains` settings: accounts, their order and model settings, and chains in config."""

import io
from pathlib import Path

import pytest
from pydantic import ValidationError
from rich.console import Console
from termflow.tui.menu import Menu, MenuResult

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.credential_store import has_credentials, save_codex_credentials
from pydantic_ai_pax.config.settings_store import StoredAccount
from pydantic_ai_pax.models.accounts import account_settings, accounts, login_target, pool, remember, sign_out
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import ModelProvider
from pydantic_ai_pax.ui.menus.accounts_menu import AccountsMenu, account_options
from pydantic_ai_pax.ui.menus.field_menu import Runners
from pydantic_ai_pax.ui.menus.model_picker import DeleteModel, EditChain, RenameChain, model_command
from tests.pax.menu_script import QUIET, Script, make_context, pick
from tests.pax.test_accounts import CODEX, answers, plugin_login, store_at
from tests.pax.test_model_chains import CLOSE
from tests.pax.test_plugin_menu import FakeMenu

LISTED = Settings.model_validate(
    {
        'accounts': [
            {'account': 'openai-codex@work', 'label': 'Work'},
            {'account': 'openai-codex@default', 'settings': {'max_tokens': 7}},
            {'account': 'openai-codex@lab'},
        ]
    }
)


def test_accounts_and_chains_are_validated() -> None:
    assert LISTED.accounts[1].account == 'openai-codex' and LISTED.accounts[1].profile is None
    assert LISTED.accounts[0].provider == 'openai-codex' and LISTED.accounts[0].profile == 'work'
    # Keys a newer Pax adds are ignored, so a shared file still loads.
    later = Settings.model_validate({'accounts': [{'account': 'openai', 'threshold': 0.8}]})
    assert later.accounts[0].account == 'openai'
    for bad, message in [
        ({'account': 'openai@*'}, 'name one account'),
        ({'account': 'openai@Work'}, 'Profile'),
        ({'account': 'openai:gpt-5'}, 'name one account'),
        ({'account': 'mcp\\tools'}, 'name one account'),
        ({'account': '../keys'}, 'name one account'),
        ({'account': 'openai', 'label': 'bad\x1b[2J'}, 'printable'),
        ({'account': 'openai', 'settings': {'api_key': 'KEY'}}, 'Set api_key in /model settings'),
        ({'account': 'openai', 'settings': {'custom_params': [], 'base_url': 'x'}}, 'Set base_url, custom_params in'),
        ({'account': 'openai', 'settings': {'max_tokens': 'many'}}, 'max_tokens'),
    ]:
        with pytest.raises(ValidationError, match=message):
            Settings.model_validate({'accounts': [bad]})
    with pytest.raises(ValidationError, match='listed more than once: openai'):
        Settings.model_validate({'accounts': [{'account': 'openai'}, {'account': 'openai@default'}]})
    for chains, message in [
        ({'Team': ['a:1', 'b:2']}, 'Chain name'),
        ({'team': ['a:1']}, 'at least two models'),
        ({'team': ['a:1', 'chain:other']}, 'not a chain'),
        ({'team': ['a:1', 'gpt-5']}, 'not a chain'),
        ({'team': ['a:1', 'b:\x1b[2J']}, 'not a chain'),
    ]:
        with pytest.raises(ValidationError, match=message):
            Settings.model_validate({'chains': chains})


def test_listed_accounts_come_first_and_alone_make_the_pool(tmp_path: Path) -> None:
    store = store_at(tmp_path)
    for profile in ('home', 'work'):
        save_codex_credentials(account=f'openai-codex@{profile}', value=CODEX)
    save_codex_credentials(account='openai-codex', value=CODEX)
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
        save_codex_credentials(account=name, value=CODEX)
    menu = AccountsMenu(store, listed=LISTED.accounts)
    rows = {row.description: row for row in menu.items() if row.description}
    fake = FakeMenu()
    menu.move_up(fake, rows['openai-codex@lab'])
    assert menu.notice == 'Its place comes from the accounts.list setting.' and fake.redraws
    menu.notice = None
    assert 'this one is number 1.' in menu.details(rows['openai-codex@work'])
    assert '@*:MODEL skips it: accounts.list lists the ones it tries.' in menu.details(rows['openai-codex@home'])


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
    save_codex_credentials(account='mcp-tools', value='{}')
    listed = Settings.model_validate({'accounts': [{'account': 'mcp-tools'}]}).accounts
    (item,) = accounts(store, listed)
    assert not item.signed_in
    assert sign_out(store, item) == 'mcp-tools is not signed in.'
    assert has_credentials(account='mcp-tools')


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
    store.add_account(StoredAccount(provider='claude-code', profile='home', plugin_login='claude'))
    store.add_account(StoredAccount(provider='claude-code', profile='work', plugin_login='claude'))
    model = await resolver.resolve('chain:team')
    assert isinstance(model, FallbackModel)
    assert answers(model) == ['home answered opus', 'work answered opus', 'side answered haiku']


async def test_configured_chains_are_listed_but_changed_only_in_settings(tmp_path: Path) -> None:
    context, _ = make_context(tmp_path)
    context.store.save_chain(name='team', models=['a:1', 'b:2'])
    context.store.save_chain(name='mine', models=['a:1', 'c:3'])
    context.settings = Settings.model_validate({'chains': {'team': ['openai:gpt-5', 'anthropic:claude-sonnet-4-5']}})
    assert context.chains() == {'mine': ['a:1', 'c:3'], 'team': ['openai:gpt-5', 'anthropic:claude-sonnet-4-5']}
    assert context.models().count('chain:team') == 1
    context.settings = Settings.model_validate({'chains': {'other': ['openai:gpt-5', 'anthropic:claude-sonnet-4-5']}})
    assert context.models()[-1] == 'chain:other'
    refused = 'chain:other is set in the models.chains setting; change it there.'
    for action in (EditChain(name='other'), RenameChain(name='other'), DeleteModel(name='chain:other')):
        shown: list[list[str]] = []
        script = Script(lists=[pick(action), CLOSE], choices=[], texts=[])

        def run_list(menu: Menu, script: Script = script, shown: list[list[str]] = shown) -> MenuResult:
            shown.append([item.label for item in menu._items])  # pyright: ignore[reportPrivateUsage]
            return script.run_list(menu)

        runners = Runners(run_list=run_list, run_choice=script.run_choice, run_text=script.run_text)
        assert await model_command(context, [], console=QUIET, runners=runners) == 'No changes.'
        assert 'chain:other (settings)' in shown[0] and refused in shown[1]
    assert 'other' not in context.store.chains()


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
    assert context.model_overrides('openai@work:gpt-5') == {'temperature': 0.2}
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

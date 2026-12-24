"""A model's `api_key` setting names the `/keys` entry its provider is built with."""

from __future__ import annotations

import io
import json
import os
import sqlite3
from pathlib import Path

import pytest
from anthropic import AsyncAnthropic
from keyring.errors import KeyringError
from rich.console import Console
from termflow.tui.menu import MenuResult

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers import Provider
from pydantic_ai_pax.builtin_plugins.web.menu_forms import menu_info, run_action
from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.config.api_keys import KeyReference, save_key
from pydantic_ai_pax.config.credential_store import save_credentials
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import compatible, key_profiles, openrouter
from pydantic_ai_pax.models.connections import save_token_connection
from pydantic_ai_pax.models.model_settings import ModelSettingsForm
from pydantic_ai_pax.models.profiles import KEY_NAME
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import ModelProvider
from pydantic_ai_pax.ui.menus.dialogs import run_settings_menu
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource, model_settings_menu
from tests.pax.dialog_script import Answer, Back, Pick, ScriptedDialogs, Type
from tests.pax.menu_script import Script, pick, typed


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SettingsStore:
    """The environment's key, a saved `/keys` entry, and a `work` profile with a key of its own."""
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-env')
    save_key(name='TEAM_KEY', value='sk-team')
    save_credentials(account='openai@work', value=json.dumps({'token': 'sk-work'}))
    return SettingsStore(tmp_path / 'config.db')


def resolver(store: SettingsStore, providers: dict[str, ModelProvider] | None = None) -> ModelResolver:
    return ModelResolver(console=Console(file=io.StringIO()), plugins=lambda: providers or {}, store=store)


def key(model: Model | str) -> str:
    assert isinstance(model, OpenAIResponsesModel)
    return model.client.api_key


async def test_a_saved_key_replaces_the_environment_key(store: SettingsStore) -> None:
    models = resolver(store)
    assert await models.resolve('openai:gpt-5') == 'openai:gpt-5'  # Core's own, with `OPENAI_API_KEY`.
    store.save_model_settings('openai:gpt-5', {'api_key': 'TEAM_KEY'})
    assert key(await models.resolve('openai:gpt-5')) == 'sk-team'
    # The default account is the environment's, so it takes the plain model's key; a profile keeps its own.
    assert key(await models.resolve('openai@default:gpt-5')) == 'sk-team'
    assert key(await models.resolve('openai@work:gpt-5')) == 'sk-work'
    assert key(await models.resolve('openai@*:gpt-5')) == 'sk-work'  # The one signed-in account.
    store.save_model_settings('openai@work:gpt-5', {'api_key': 'TEAM_KEY'})
    assert key(await models.resolve('openai@work:gpt-5')) == 'sk-team'


async def test_a_deleted_key_fails_closed(store: SettingsStore) -> None:
    store.save_model_settings('openai:gpt-5', {'api_key': 'GONE_KEY'})
    with pytest.raises(
        UserError,
        match=r'^Saved API key GONE_KEY is missing\. Restore it in /keys or reset api_key in /model settings\.$',
    ):
        await resolver(store).resolve('openai:gpt-5')


async def test_models_that_take_their_key_elsewhere_fail_clearly(store: SettingsStore) -> None:
    models = resolver(store, {'single': ModelProvider(prefix='single', resolve=lambda name: TestModel())})
    store.save_chain(name='both', models=['openai:gpt-5', 'openai:gpt-4.1'])
    for name, provider in (
        ('github-copilot:gpt-5', 'github-copilot'),
        ('openai-codex:gpt-5', 'openai-codex'),
        ('snowflake:claude-sonnet-4-5', 'snowflake'),
        ('single:x', 'single'),
        ('chain:both', 'chain:both'),
        ('openai@*:gpt-5', r'openai@\*:gpt-5'),
    ):
        store.save_model_settings(name, {'api_key': 'TEAM_KEY'})
        with pytest.raises(UserError, match=f'{provider} takes no API key from /model settings'):
            await models.resolve(name)


async def test_connection_models_accept_saved_api_key_in_model_settings(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenRouter and compatible servers accept per-model `/keys` overrides in `/model settings`."""
    models = resolver(store)
    monkeypatch.setenv('OPENROUTER_API_KEY', 'never-sent')
    monkeypatch.setenv('OPENAI_API_KEY', 'never-sent')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'never-sent')

    # Unset row notes point to the connection or profile sign-in, never environment variables.
    or_row = FieldMenu(ModelSettingsSource(store, 'openrouter:openai/gpt-5', offer_keys=True)).row_for('api_key')
    assert or_row is not None and (or_row.choices, or_row.note) == (('TEAM_KEY',), 'from the openrouter connection')
    oc_row = FieldMenu(ModelSettingsSource(store, 'openai-compatible:my/model', offer_keys=True)).row_for('api_key')
    assert oc_row is not None and (oc_row.choices, oc_row.note) == (
        ('TEAM_KEY',),
        'from the openai-compatible connection',
    )
    ac_row = FieldMenu(ModelSettingsSource(store, 'anthropic-compatible:glm-5.3')).row_for('api_key')
    assert ac_row is not None and ac_row.note == 'from the anthropic-compatible connection'
    or_work_row = FieldMenu(ModelSettingsSource(store, 'openrouter@work:openai/gpt-5')).row_for('api_key')
    assert or_work_row is not None and or_work_row.note == 'from the openrouter@work sign-in'

    # OpenRouter with per-model api_key works even without a saved connection.
    store.save_model_settings('openrouter:openai/gpt-5', {'api_key': 'TEAM_KEY'})
    built_or = await models.resolve('openrouter:openai/gpt-5')
    assert isinstance(built_or, OpenRouterModel) and built_or.client.api_key == 'sk-team'
    # `@default` inherits the plain model's api_key.
    default_or = FieldMenu(ModelSettingsSource(store, 'openrouter@default:openai/gpt-5')).row_for('api_key')
    assert default_or is not None and default_or.note == 'from TEAM_KEY, saved for openrouter:openai/gpt-5'
    built_or_default = await models.resolve('openrouter@default:openai/gpt-5')
    assert isinstance(built_or_default, OpenRouterModel) and built_or_default.client.api_key == 'sk-team'

    # OpenAI-compatible and Anthropic-compatible with both base_url + api_key work without a saved connection.
    store.save_model_settings(
        'openai-compatible:my/model', {'base_url': 'https://lab.example/v1', 'api_key': 'TEAM_KEY'}
    )
    built_oc = await models.resolve('openai-compatible:my/model')
    assert isinstance(built_oc, OpenAIChatModel)
    assert (
        built_oc.client.api_key == 'sk-team' and str(built_oc.client.base_url).rstrip('/') == 'https://lab.example/v1'
    )

    store.save_model_settings(
        'anthropic-compatible:glm-5.3', {'base_url': 'https://lab.example/v1', 'api_key': 'TEAM_KEY'}
    )
    built_ac = await models.resolve('anthropic-compatible:glm-5.3')
    assert isinstance(built_ac, AnthropicModel) and isinstance(built_ac.client, AsyncAnthropic)
    assert built_ac.client.api_key == 'sk-team' and built_ac.base_url == 'https://lab.example'

    # Compatible server with saved connection + api_key override uses connection URL and overridden key.
    save_token_connection(
        compatible.Connection(url='http://localhost:8000', token=KeyReference(name='TEAM_KEY')),
        account='openai-compatible',
    )
    save_key(name='OTHER_KEY', value='sk-other')
    store.save_model_settings('openai-compatible:served', {'api_key': 'OTHER_KEY'})
    built_override = await models.resolve('openai-compatible:served')
    assert isinstance(built_override, OpenAIChatModel)
    assert built_override.client.api_key == 'sk-other'
    assert str(built_override.client.base_url).rstrip('/') == 'http://localhost:8000/v1'

    # Deprecated `vllm:` prefix accepts api_key too.
    save_token_connection(compatible.Connection(url='http://vllm.local:8000'), account='vllm')
    store.save_model_settings('vllm:llama', {'api_key': 'OTHER_KEY'})
    built_vllm = await models.resolve('vllm:llama')
    assert isinstance(built_vllm, OpenAIChatModel) and built_vllm.client.api_key == 'sk-other'

    # Deleted key fails closed for both OpenRouter and compatible connections.
    save_token_connection(openrouter.Connection(token=KeyReference(name='TEAM_KEY')), account='openrouter')
    for model_name in ('openrouter:openai/gpt-5', 'openai-compatible:served'):
        store.save_model_settings(model_name, {'api_key': 'GONE_KEY'})
        with pytest.raises(UserError, match='Saved API key GONE_KEY is missing'):
            await models.resolve(model_name)


def test_the_row_offers_saved_keys_and_names_the_environment_key(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = ModelSettingsSource(store, 'openai:gpt-5', offer_keys=True)
    row = FieldMenu(source).row_for('api_key')
    assert row is not None
    assert (row.label, row.choices, row.note) == ('API Key', ('TEAM_KEY',), 'from OPENAI_API_KEY in the environment')
    assert source.problem(row, 'OTHER_KEY') == 'OTHER_KEY is not in /keys. Save the key there first.'
    assert source.problem(row, 'sk-team') == "String should match pattern '^[A-Z_][A-Z0-9_]*$'"  # Never the key.
    assert source.apply(row, 'TEAM_KEY') == 'Saved api_key for openai:gpt-5. Applies when this model is selected.'
    assert ModelSettingsForm(api_key='TEAM_KEY').to_model_settings() is None
    row = FieldMenu(source).row_for('api_key')
    assert row is not None and row.note == ''
    work = FieldMenu(ModelSettingsSource(store, 'openai@work:gpt-5')).row_for('api_key')
    assert work is not None and work.note == 'from the openai@work sign-in'
    default = FieldMenu(ModelSettingsSource(store, 'openai@default:gpt-5')).row_for('api_key')
    assert default is not None and (default.choices, default.note) == ((), 'from TEAM_KEY, saved for openai:gpt-5')
    assert FieldMenu(ModelSettingsSource(store, 'openai@*:gpt-5')).row_for('api_key') is None
    monkeypatch.setenv('GEMINI_API_KEY', 'sk-gemini')
    gemini = FieldMenu(ModelSettingsSource(store, 'google:gemini-2.5-pro')).row_for('api_key')
    assert gemini is not None and gemini.note == 'from GEMINI_API_KEY in the environment'
    for name in (
        'PYDANTIC_AI_GATEWAY_API_KEY',
        'PAIG_API_KEY',
        'PYDANTIC_AI_GATEWAY_BASE_URL',
        'PAIG_BASE_URL',
        'LOGFIRE_BASE_URL',
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_secret')
    gateway_row = FieldMenu(ModelSettingsSource(store, 'gateway/openai:gpt-5')).row_for('api_key')
    assert gateway_row is not None and gateway_row.note == 'from LOGFIRE_API_KEY in the environment'
    # A Logfire key that `gateway_provider()` would not use names no source here either.
    monkeypatch.setenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://proxy.example.com')
    gateway_row = FieldMenu(ModelSettingsSource(store, 'gateway/openai:gpt-5')).row_for('api_key')
    assert gateway_row is not None and gateway_row.note == ''
    # Likewise when a dotenv LOGFIRE_BASE_URL was ignored and no custom base URL is set.
    monkeypatch.delenv('PYDANTIC_AI_GATEWAY_BASE_URL')
    monkeypatch.setenv('PAX_DOTENV_IGNORED_LOGFIRE_BASE_URL', '1')
    gateway_row = FieldMenu(ModelSettingsSource(store, 'gateway/openai:gpt-5')).row_for('api_key')
    assert gateway_row is not None and gateway_row.note == ''
    monkeypatch.delenv('OPENAI_API_KEY')
    unset = FieldMenu(ModelSettingsSource(store, 'openai:gpt-4.1')).row_for('api_key')
    assert unset is not None and unset.note == ''
    for name, settings_as in (('github-copilot:gpt-5', None), ('single:x', None), ('chain:both', 'openai:gpt-5')):
        assert FieldMenu(ModelSettingsSource(store, name, settings_as=settings_as)).row_for('api_key') is None


def test_building_a_gateway_model_never_sends_a_dotenv_logfire_key_pax_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `.env` Logfire key whose file's `LOGFIRE_BASE_URL` Pax ignored builds no Gateway provider."""
    for name in ('PYDANTIC_AI_GATEWAY_API_KEY', 'PAIG_API_KEY', 'PYDANTIC_AI_GATEWAY_BASE_URL', 'PAIG_BASE_URL'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_secret')
    assert key_profiles.build_provider('gateway/openai').base_url == 'https://gateway-us.pydantic.dev/proxy/openai/'
    monkeypatch.setenv('PAX_DOTENV_IGNORED_LOGFIRE_BASE_URL', '1')
    with pytest.raises(UserError, match='Set the `PYDANTIC_AI_GATEWAY_API_KEY` environment variable'):
        key_profiles.build_provider('gateway/openai')
    # The key itself stays in the environment for Pax's Logfire tools.
    assert os.environ['LOGFIRE_API_KEY'] == 'pylf_v1_us_secret'
    # With the marker set, a real Gateway variable still builds, and so does an explicit key.
    monkeypatch.setenv('PYDANTIC_AI_GATEWAY_API_KEY', 'pylf_v1_us_gateway')
    assert key_profiles.build_provider('gateway/openai').base_url == 'https://gateway-us.pydantic.dev/proxy/openai/'
    monkeypatch.delenv('PYDANTIC_AI_GATEWAY_API_KEY')
    built = key_profiles.build_provider('gateway/openai', key='pylf_v1_us_secret')
    assert built.base_url == 'https://gateway-us.pydantic.dev/proxy/openai/'


async def test_resolving_a_plain_gateway_model_never_counts_a_dotenv_logfire_key_pax_ignored(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default resolver path raises the missing-key error instead of returning the name for core to build."""
    for name in ('PYDANTIC_AI_GATEWAY_API_KEY', 'PAIG_API_KEY', 'PYDANTIC_AI_GATEWAY_BASE_URL', 'PAIG_BASE_URL'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_secret')
    resolver = ModelResolver(console=Console(file=io.StringIO()), store=store)
    assert await resolver.resolve('gateway/openai:gpt-5') == 'gateway/openai:gpt-5'
    monkeypatch.setenv('PAX_DOTENV_IGNORED_LOGFIRE_BASE_URL', '1')
    with pytest.raises(UserError, match='Set the `PYDANTIC_AI_GATEWAY_API_KEY` environment variable'):
        await resolver.resolve('gateway/openai:gpt-5')
    assert os.environ['LOGFIRE_API_KEY'] == 'pylf_v1_us_secret'


def test_model_and_key_names_share_one_pattern() -> None:
    assert KeyReference.model_fields['name'].metadata[0].pattern == KEY_NAME
    assert ModelSettingsForm.model_fields['api_key'].metadata[0].pattern == KEY_NAME


def test_each_provider_names_its_key_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert [key_profiles.key_variables(provider) for provider in ('openai', 'cohere', 'gateway/openai')] == [
        ('OPENAI_API_KEY',),
        ('CO_API_KEY',),
        ('PYDANTIC_AI_GATEWAY_API_KEY', 'PAIG_API_KEY', 'LOGFIRE_API_KEY'),
    ]
    assert key_profiles.key_variables('google-decisions') == ('GOOGLE_API_KEY', 'GEMINI_API_KEY')
    assert key_profiles.key_variables('google-interactions') == ('GOOGLE_API_KEY', 'GEMINI_API_KEY')
    assert key_profiles.key_variables('google-cloud') == key_profiles.key_variables('litellm') == ()
    assert key_profiles.key_variables('cloudflare') == ('CLOUDFLARE_API_TOKEN',)
    assert key_profiles.key_variables('cloudflare-decisions') == ('CLOUDFLARE_API_TOKEN',)
    assert key_profiles.key_variables('openrouter-decisions') == ('OPENROUTER_API_KEY',)
    assert [key_profiles.key_variables(provider) for provider in ('orcarouter', 'refuseless')] == [
        ('ORCAROUTER_API_KEY',),
        ('REFUSELESS_API_KEY',),
    ]
    assert [key_profiles.key_variables(provider) for provider in ('synthetic', 'deepinfra')] == [
        ('SYNTHETIC_API_KEY',),
        ('DEEPINFRA_API_KEY',),
    ]
    assert key_profiles.takes_key('gateway/openai')

    def missing_extra(provider: str) -> type[Provider[object]]:
        raise ImportError(f'install the `{provider}` extra')

    monkeypatch.setattr(key_profiles, 'infer_provider_class', missing_extra)
    assert key_profiles.takes_key('mistral')


@pytest.mark.parametrize('existing', [False, True])
async def test_create_and_select_key(tmp_path: Path, existing: bool) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    if existing:
        api_keys.save_key(name='OLD', value='old-secret')
        store.save_model_settings('openai:gpt-5', {'api_key': 'OLD'})
    menu = model_settings_menu(store, 'openai:gpt-5')
    dialogs = ScriptedDialogs([Pick(value='add'), Type(text='my_key'), Type(text='new-secret')])
    messages = await run_action(menu, path=[], key='api_key', dialogs=dialogs, owner='/model')
    assert store.model_settings('openai:gpt-5') == {'api_key': 'MY_KEY'}
    assert key(await resolver(store).resolve('openai:gpt-5')) == 'new-secret'
    assert api_keys.load_keys()['MY_KEY'].get_secret_value() == 'new-secret'
    assert [option.value for option in dialogs.asked[0].options] == (['OLD', 'add'] if existing else ['add'])
    assert [asked.secret for asked in dialogs.asked] == [False, False, True]
    assert 'Saved MY_KEY' in messages[0] and 'Saved api_key for openai:gpt-5' in messages[0]
    assert 'new-secret' not in str(messages) + str(menu_info(menu, [])) + str(dialogs.asked)
    assert not dialogs.unused
    if existing:
        assert api_keys.load_keys()['OLD'].get_secret_value() == 'old-secret'
    # Reopening reads the new key and focuses its name.
    dialogs = ScriptedDialogs([Back()])
    assert await menu.actions['api_key'](dialogs) == []
    assert [option.value for option in dialogs.asked[0].options][-2:] == ['MY_KEY', 'add']
    assert dialogs.asked[0].current == 'MY_KEY'


@pytest.mark.parametrize(
    'answers',
    [[Back()], [Pick(value='add'), Back()], [Pick(value='add'), Type(text='NEW'), Back()]],
)
async def test_cancellation_keeps_current_key(store: SettingsStore, answers: list[Answer]) -> None:
    store.save_model_settings('openai:gpt-5', {'api_key': 'TEAM_KEY', 'base_url': 'https://example.test/v1'})
    menu = model_settings_menu(store, 'openai:gpt-5')
    assert await menu.actions['api_key'](ScriptedDialogs(answers)) == []
    assert store.model_settings('openai:gpt-5') == {'api_key': 'TEAM_KEY', 'base_url': 'https://example.test/v1'}
    assert list(api_keys.load_keys()) == ['TEAM_KEY']


async def test_terminal_selects_saved_key_and_resets(store: SettingsStore) -> None:
    store.save_model_settings('openai:gpt-5', {'base_url': 'https://example.test/v1'})
    menu = model_settings_menu(store, 'openai:gpt-5')
    script = Script(lists=[pick('api_key'), MenuResult(cancelled=True)], choices=[pick('TEAM_KEY')], texts=[])
    assert await run_settings_menu(menu, script.runners) == [
        'Saved api_key for openai:gpt-5. Applies when this model is selected.'
    ]
    assert store.model_settings('openai:gpt-5') == {'base_url': 'https://example.test/v1', 'api_key': 'TEAM_KEY'}
    row = next(row for row in menu.source.rows() if row.key == 'api_key')
    menu.source.reset(row)
    assert store.model_settings('openai:gpt-5') == {'base_url': 'https://example.test/v1'}


async def test_terminal_creates_key(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    script = Script(
        lists=[pick('api_key'), MenuResult(cancelled=True)],
        choices=[pick('add')],
        texts=[typed('TEAM'), typed('team-secret')],
    )
    messages = await run_settings_menu(model_settings_menu(store, 'openai:gpt-5'), script.runners)
    assert store.model_settings('openai:gpt-5') == {'api_key': 'TEAM'}
    assert key(await resolver(store).resolve('openai:gpt-5')) == 'team-secret'
    assert script.opened == ['list', 'choice', 'text', 'text', 'list']
    assert 'team-secret' not in str(messages)


@pytest.mark.parametrize('failure', [OSError('private-secret'), KeyringError('private-secret')])
async def test_storage_error_is_sanitized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception) -> None:
    store = SettingsStore(tmp_path / 'config.db')

    def broken(*, name: str, value: str, replace: bool = True) -> str:
        raise failure

    monkeypatch.setattr(api_keys, 'save_key', broken)
    dialogs = ScriptedDialogs([Pick(value='add'), Type(text='TEAM'), Type(text='new-secret')])
    with pytest.raises(ValueError, match=r'^Credential operation failed\. Check your credential backend\.$'):
        await model_settings_menu(store, 'openai:gpt-5').actions['api_key'](dialogs)
    assert store.model_settings('openai:gpt-5') == {}
    assert api_keys.load_keys() == {}


@pytest.mark.parametrize('create', [False, True])
@pytest.mark.parametrize('failure', [OSError('private-secret'), sqlite3.OperationalError('private-secret')])
async def test_selection_failure_preserves_saved_key_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, create: bool, failure: Exception
) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    api_keys.save_key(name='OLD', value='old-secret')
    store.save_model_settings('openai:gpt-5', {'api_key': 'OLD'})
    if not create:
        api_keys.save_key(name='TEAM', value='new-secret')

    def broken(model: str, settings: object) -> None:
        raise failure

    monkeypatch.setattr(store, 'save_model_settings', broken)
    answers: list[Answer] = (
        [Pick(value='add'), Type(text='TEAM'), Type(text='new-secret')] if create else [Pick(value='TEAM')]
    )
    menu = model_settings_menu(store, 'openai:gpt-5')
    with pytest.raises(ValueError) as error:
        await run_action(menu, path=[], key='api_key', dialogs=ScriptedDialogs(answers), owner='/model')
    message = str(error.value)
    assert 'Could not select API key `TEAM` for `openai:gpt-5`.' in message
    assert ('Saved TEAM' in message) is create
    assert 'private-secret' not in message and 'new-secret' not in message
    assert 'credential backend' not in message
    assert api_keys.load_keys()['TEAM'].get_secret_value() == 'new-secret'
    assert store.model_settings('openai:gpt-5') == {'api_key': 'OLD'}


async def test_concurrent_creation_does_not_replace_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    save = api_keys.save_key

    def concurrently_saved(*, name: str, value: str, replace: bool = True) -> str:
        save(name=name, value='other-session-secret')
        return save(name=name, value=value, replace=replace)

    monkeypatch.setattr(api_keys, 'save_key', concurrently_saved)
    dialogs = ScriptedDialogs([Pick(value='add'), Type(text='TEAM'), Type(text='new-secret')])
    with pytest.raises(ValueError, match='TEAM is already saved'):
        await model_settings_menu(store, 'openai:gpt-5').actions['api_key'](dialogs)
    assert store.model_settings('openai:gpt-5') == {}
    assert api_keys.load_keys()['TEAM'].get_secret_value() == 'other-session-secret'


async def test_models_without_api_key_have_no_picker(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    menu = model_settings_menu(store, 'openai-codex:gpt-5')
    assert 'api_key' not in [row.key for row in menu.source.rows()]
    dialogs = ScriptedDialogs([])
    with pytest.raises(ValueError, match='This model takes no API key'):
        await menu.actions['api_key'](dialogs)
    assert dialogs.asked == []

"""Hosted provider routing and credentials, with recorded chat and streaming where credentials are available."""

import io
import json
import os
from pathlib import Path

import pytest
from anyio import to_thread
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import override_allow_model_requests
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai_pax.auth import CodexAuth, login_command
from pydantic_ai_pax.config.api_keys import KeyReference, save_key
from pydantic_ai_pax.config.credential_store import save_codex_credentials
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import key_profiles
from pydantic_ai_pax.models.accounts import accounts, login_choices, sign_out
from pydantic_ai_pax.models.model_catalog import catalog, check_installed, runnable_providers
from pydantic_ai_pax.models.model_options import model_options
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import PluginLogin
from pydantic_ai_pax.runtime.git_command import git_environment


@pytest.mark.vcr
@pytest.mark.parametrize('name', ['deepinfra:Qwen/Qwen4-Max', 'refuseless:glm-5.3-abliterated'])
@pytest.mark.parametrize('stream', [False, True])
async def test_hosted_chat_completion(name: str, stream: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Recorded inference checks that the resolved models actually speak the hosted Chat Completions APIs."""
    variable = f'{name.partition(":")[0].upper()}_API_KEY'
    monkeypatch.setenv(variable, os.environ.get(variable, 'mock-api-key'))
    model = await ModelResolver(console=Console(file=io.StringIO())).resolve(name)
    assert isinstance(model, OpenAIChatModel)
    # Cassette matching ignores the request body, so pin the model ID that gets sent.
    assert model.model_name == name.partition(':')[2]
    with override_allow_model_requests(True):
        async with Agent(model) as agent:
            if stream:
                async with agent.run_stream('Reply with exactly OK.') as result:
                    output = await result.get_output()
            else:
                output = (await agent.run('Reply with exactly OK.')).output
    assert output.strip().rstrip('.') == 'OK'


# The tests below are not VCR tests: they check which key and endpoint Pax selects, and cassette matching on
# method and URI can't see the key.
SERVICES = (
    ('orcarouter', 'https://api.orcarouter.ai/v1/'),
    ('refuseless', 'https://api.refuseless.com/v1/'),
    ('synthetic', 'https://api.synthetic.new/openai/v1/'),
    ('deepinfra', 'https://api.deepinfra.com/v1/openai/'),
)
PROVIDERS = [provider for provider, _ in SERVICES]


@pytest.mark.parametrize(('provider', 'endpoint'), SERVICES)
async def test_named_provider_resolves_with_its_own_environment(
    provider: str, endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(f'{provider.upper()}_API_KEY', 'service-key')
    monkeypatch.setenv('OPENAI_API_KEY', 'never-send-this')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://wrong.example/v1')
    resolver = ModelResolver(console=Console(file=io.StringIO()))
    model = await resolver.resolve(f'{provider}:vendor/model:tag')
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == 'vendor/model:tag'
    assert model.system == provider
    assert str(model.client.base_url) == endpoint
    assert model.client.api_key == 'service-key'
    assert provider in runnable_providers()
    assert any(item.provider == provider for item in catalog())
    assert key_profiles.supports(provider, profile=None)
    assert {'base_url', 'api_key'} <= model_options(model=f'{provider}:vendor/model').keys()
    assert {'openai_reasoning_effort', 'openai_text_verbosity', 'service_tier'} <= model_options(
        model=f'{provider}:openai/gpt-6'
    ).keys()
    check_installed(f'{provider}:vendor/model')


@pytest.mark.parametrize('provider', PROVIDERS)
def test_commands_do_not_get_the_api_key(provider: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(f'{provider.upper()}_API_KEY', 'service-key')
    assert f'{provider.upper()}_API_KEY' not in git_environment()


@pytest.mark.parametrize('provider', PROVIDERS)
async def test_missing_key_never_falls_back_to_openai(provider: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(f'{provider.upper()}_API_KEY', raising=False)
    monkeypatch.setenv('OPENAI_API_KEY', 'never-send-this')
    resolver = ModelResolver(console=Console(file=io.StringIO()))
    with pytest.raises(UserError, match=f'Set `{provider.upper()}_API_KEY` or connect with `/login {provider}`'):
        await resolver.resolve(f'{provider}:model')


@pytest.mark.parametrize(('provider', 'endpoint'), SERVICES)
@pytest.mark.parametrize('profile', ['', '@work'])
async def test_login_saves_and_resolves_the_selected_account(
    provider: str, endpoint: str, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def prompt_api_key(*, prompt: object, label: str) -> KeyReference:
        return KeyReference(name='SERVICE_KEY')

    save_key(name='SERVICE_KEY', value='saved-key')
    monkeypatch.setattr(key_profiles, 'prompt_api_key', prompt_api_key)
    monkeypatch.setenv(f'{provider.upper()}_API_KEY', 'environment-key')
    console = Console(file=io.StringIO())
    message = await login_command([f'{provider}{profile}'], codex=CodexAuth(console))
    assert f'{provider}{profile} connected' in message
    model = await ModelResolver(console=console).resolve(f'{provider}{profile}:model')
    assert isinstance(model, OpenAIChatModel)
    assert model.client.api_key == 'saved-key'
    assert str(model.client.base_url) == endpoint


@pytest.mark.parametrize('provider', PROVIDERS)
async def test_default_login_is_listed_and_can_sign_out(
    provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def prompt_api_key(*, prompt: object, label: str) -> KeyReference:
        return KeyReference(name='SERVICE_KEY')

    save_key(name='SERVICE_KEY', value='saved-key')
    monkeypatch.setattr(key_profiles, 'prompt_api_key', prompt_api_key)
    monkeypatch.delenv(f'{provider.upper()}_API_KEY', raising=False)
    await login_command([provider], codex=CodexAuth(Console(file=io.StringIO())))
    store = SettingsStore(tmp_path / 'settings.db')
    [item] = [item for item in accounts(store) if item.provider == provider]
    assert (item.profile, item.signed_in) == (None, True)
    # In a thread, as the menu does: it imports every provider's SDK.
    choices = await to_thread.run_sync(login_choices, dict[str, PluginLogin]())
    assert next(choice for choice in choices if choice.provider == provider).has_default
    assert sign_out(store, item) == f'Signed out of {provider}.'
    assert not [item for item in accounts(store) if item.provider == provider]


@pytest.mark.parametrize('provider', PROVIDERS)
@pytest.mark.parametrize('profile', ['', '@work'])
async def test_model_key_and_endpoint_overrides(
    provider: str, profile: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(f'{provider.upper()}_API_KEY', 'environment-key')
    save_key(name='OVERRIDE', value='override-key')
    store = SettingsStore(tmp_path / 'settings.db')
    name = f'{provider}{profile}:model'
    store.save_model_settings(name, {'api_key': 'OVERRIDE', 'base_url': 'https://private.example/v1'})
    model = await ModelResolver(console=Console(file=io.StringIO()), store=store).resolve(name)
    assert isinstance(model, OpenAIChatModel)
    assert model.client.api_key == 'override-key'
    assert str(model.client.base_url) == 'https://private.example/v1/'
    assert model.system == provider


@pytest.mark.parametrize('provider', PROVIDERS)
async def test_explicit_profile_does_not_fall_back_to_environment(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(f'{provider.upper()}_API_KEY', 'environment-key')
    resolver = ModelResolver(console=Console(file=io.StringIO()))
    with pytest.raises(UserError, match='is not connected'):
        await resolver.resolve(f'{provider}@missing:model')
    save_codex_credentials(value=json.dumps({'token': ''}), account=provider)
    with pytest.raises(UserError, match='credentials are invalid'):
        await resolver.resolve(f'{provider}:model')

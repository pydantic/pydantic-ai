"""Auth profiles (`PROVIDER@PROFILE:MODEL`, `/login NAME@PROFILE`) and fallback chains (`chain:NAME`)."""

import io
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from anthropic import AsyncAnthropic
from inline_snapshot import snapshot
from openai import AsyncOpenAI
from pydantic import SecretStr
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, override_allow_model_requests
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.github_copilot import GitHubCopilotCredentials
from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexOAuthFlow
from pydantic_ai_pax import chat
from pydantic_ai_pax.app import create_stock_agent
from pydantic_ai_pax.auth import CodexAuth, CodexCredentials, login_command
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.api_keys import KeyReference, key_users, load_keys, save_key, save_key_connection
from pydantic_ai_pax.config.credential_store import (
    credentials_path,
    load_credentials,
    profile_accounts,
    save_credentials,
)
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import SignInCancelled, compatible, github_copilot, key_profiles, openrouter
from pydantic_ai_pax.models.chains import settings_model
from pydantic_ai_pax.models.model_catalog import check_installed
from pydantic_ai_pax.models.model_options import model_options, validate_model_options
from pydantic_ai_pax.models.model_settings import ModelSettingsForm
from pydantic_ai_pax.models.profiles import (
    ModelRef,
    base_model,
    has_profile,
    is_pooled,
    parse_model,
    provider_of,
    same_account,
    with_profile,
)
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import ModelProvider, PluginLogin
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource, model_settings_summary
from tests.pax.dialog_script import Answer, Back, Confirm, Pick, Type, script_command_dialogs
from tests.pax.test_app_edges import inputs
from tests.pax.test_auth import fake_browser, never_pasted

CREDENTIALS = OpenAICodexCredentials(access_token='work-access', refresh_token='work-refresh', account_id='work')


def resolver(tmp_path: Path, providers: dict[str, ModelProvider] | None = None) -> ModelResolver:
    return ModelResolver(
        console=Console(file=io.StringIO()),
        plugins=lambda: providers or {},
        store=SettingsStore(tmp_path / 'config.db'),
    )


def test_model_names_split_into_provider_profile_and_name() -> None:
    assert parse_model('openai-codex@work:gpt-6') == ModelRef(provider='openai-codex', profile='work', name='gpt-6')
    assert parse_model('openai:gpt-5').account == 'openai'
    assert parse_model('openai@side_2:gpt-5').account == 'openai@side_2'
    # Only the prefix names a profile; Vertex model IDs keep their own `@`.
    assert parse_model('google-vertex:claude@20240620') == ModelRef(
        provider='google-vertex', profile=None, name='claude@20240620'
    )
    assert parse_model('test') == ModelRef(provider='', profile=None, name='test')
    assert is_pooled('openai@*:gpt-5') and is_pooled('openai@*')
    assert not is_pooled('openai@work:gpt-5') and not is_pooled('openai:gpt@5') and not is_pooled('openai@:gpt-5')
    assert has_profile('openai@work:gpt-5') and has_profile('openai@Bogus:gpt-5')
    assert not has_profile('openai:gpt-5') and not has_profile('google-vertex:claude@20240620')
    assert provider_of('openai-codex@work:gpt-6') == 'openai-codex'
    assert base_model('openai-codex@work:gpt-6') == 'openai-codex:gpt-6'
    assert base_model('test') == 'test'
    assert with_profile('claude-code:opus', 'work') == 'claude-code@work:opus'
    assert with_profile('claude-code:opus', None) == 'claude-code:opus'


@pytest.mark.parametrize(
    ('left', 'right', 'expected'),
    [
        ('openai:a', 'openai:b', True),
        ('openai@work:a', 'openai@work:b', True),
        ('openai@default:a', 'openai@default:b', True),
        ('openai', 'openai-chat', False),
        ('openai', 'openai:x', False),
        ('gateway/openai', 'openai', False),
        ('gateway/openai:a', 'openai:b', False),
        ('openai:', 'openai@default:', False),
        ('openai@work', 'openai@home', False),
        ('openai@work:a', 'openai@home:b', False),
        ('openai@Invalid:a', 'openai@Invalid:b', True),
        ('openai@Invalid:a', 'openai:b', False),
    ],
)
def test_same_account_matches_the_written_prefix_compare(left: str, right: str, expected: bool) -> None:
    """Not a VCR test: it tests local model-identity parsing/matching and makes no provider request."""
    assert same_account(left, right) is expected


@pytest.mark.parametrize('model', ['openai@:gpt-5', 'openai@Work:gpt-5', 'openai@a.b:gpt-5', 'openai@-x:gpt-5'])
def test_malformed_profiles_are_rejected(model: str) -> None:
    with pytest.raises(ValueError, match=r'Profile .* must be 1 to 32 lowercase'):
        parse_model(model)


async def test_the_default_profile_names_the_account_without_a_profile() -> None:
    assert parse_model('openai-codex@default:gpt-6') == ModelRef(
        provider='openai-codex', profile='default', name='gpt-6'
    )

    async def default_only() -> str:
        return 'Signed in to the default account.'

    async def profile_only(profile: str) -> str:  # pragma: no cover -- @default is not a profile
        raise AssertionError(profile)

    plugins = {'claude': PluginLogin(name='claude', handler=default_only, profile_handler=profile_only)}
    codex = CodexAuth(Console(file=io.StringIO()))
    assert await login_command(['claude@default'], codex=codex, plugins=plugins) == 'Signed in to the default account.'


async def test_codex_profiles_sign_in_and_run_on_separate_accounts(monkeypatch: pytest.MonkeyPatch) -> None:
    async def exchange(self: OpenAICodexOAuthFlow) -> OpenAICodexCredentials:
        return CREDENTIALS

    monkeypatch.setattr(OpenAICodexOAuthFlow, 'exchange_code_from_callback', exchange)
    monkeypatch.setattr('pydantic_ai_pax.auth.open_browser', fake_browser)
    output = io.StringIO()
    auth = CodexAuth(Console(file=output), read_line=never_pasted)
    message = await login_command(['codex@work'], codex=auth)
    assert 'Codex connected as openai-codex@work; use openai-codex@work:MODEL.' in message
    assert 'ChatGPT/Codex for profile work' in output.getvalue()
    assert load_credentials() is None  # the default account is untouched
    assert await CodexCredentials(account='openai-codex@work').load() == CREDENTIALS
    with pytest.raises(UserError, match='Run /login openai-codex@home'):
        await CodexCredentials(account='openai-codex@home').load()

    default = await auth.model('openai-codex:gpt-6')
    work = await auth.model('openai-codex@work:gpt-6')
    assert default.model_name == work.model_name == 'gpt-6'
    assert default.provider is auth.provider
    assert work.provider is not default.provider
    assert (await auth.model('openai-codex@work:gpt-5')).provider is work.provider
    for args in (['openai-codex', 'extra'], ['github-copilot@work']):
        with pytest.raises(ValueError, match=r'Usage: /login openai-codex\[@PROFILE\]'):
            await auth.login(args)


async def test_a_plugin_login_signs_in_profiles_when_it_offers_them(tmp_path: Path) -> None:
    profiles: list[str] = []

    async def default() -> str:
        return 'Signed in.'

    async def for_profile(profile: str) -> str:
        profiles.append(profile)
        return f'Signed in as {profile}.'

    store = SettingsStore(tmp_path / 'config.db')
    codex = CodexAuth(Console(file=io.StringIO()))
    plugins = {
        'claude': PluginLogin(
            name='claude', handler=default, profile_handler=for_profile, models=('claude-code:opus',)
        ),
        'single': PluginLogin(name='single', handler=default),
    }
    assert await login_command(['claude@work'], codex=codex, plugins=plugins, store=store) == 'Signed in as work.'
    assert profiles == ['work']
    assert store.models() == ['claude-code@work:opus']
    # Without a profile, the plugin's own sign-in runs and saves the plain model name.
    assert await login_command(['claude'], codex=codex, plugins=plugins, store=store) == 'Signed in.'
    assert profiles == ['work']
    assert store.models() == ['claude-code:opus', 'claude-code@work:opus']
    with pytest.raises(ValueError, match='The single sign-in does not support profiles'):
        await login_command(['single@work'], codex=codex, plugins=plugins, store=store)
    with pytest.raises(ValueError, match='Profile'):
        await login_command(['claude@Bad'], codex=codex, plugins=plugins)


@pytest.mark.parametrize('answer', ['typed', 'saved', 'cancel', 'empty'])
async def test_a_core_provider_profile_saves_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str, store: SettingsStore
) -> None:
    save_key(name='OPENAI_WORK', value='sk-saved')
    replies: dict[str, list[Answer]] = {
        'typed': [Pick(value='enter'), Type(text='  sk-typed  '), Confirm(yes=True)],
        'saved': [Pick(value='OPENAI_WORK')],
        'cancel': [Back()],
        'empty': [Pick(value='enter'), Type(text=' ')],
    }
    dialogs = script_command_dialogs(monkeypatch, replies[answer])
    codex = CodexAuth(Console(file=io.StringIO()))
    if answer == 'empty':
        with pytest.raises(ValueError, match='An API key is required for openai@work'):
            await login_command(['openai@work'], codex=codex)
        assert load_credentials(account='openai@work') is None
        return
    message = await login_command(['openai@work'], codex=codex)
    assert dialogs.asked[0].title == 'openai API key for openai@work'
    if answer == 'cancel':
        assert message == 'Sign-in cancelled.'
        assert isinstance(message, SignInCancelled)
        assert load_credentials(account='openai@work') is None
        return
    assert message == 'openai@work connected. Credentials saved in the OS credential store. Use openai@work:MODEL.'
    assert 'openai@work' in profile_accounts()
    model = key_profiles.model('openai@work:gpt-5')
    assert isinstance(model, OpenAIResponsesModel)
    assert model.model_name == 'gpt-5'
    assert model.client.api_key == ('sk-typed' if answer == 'typed' else 'sk-saved')
    assert key_users(name='OPENAI_WORK', store=store) == ['openai@work'], 'a typed key is saved in /keys'


async def test_a_key_profile_for_a_provider_missing_other_settings_is_not_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script_command_dialogs(monkeypatch, [Type(text='sk-typed'), Type(text='sk-typed')])
    monkeypatch.delenv('OLLAMA_BASE_URL', raising=False)
    with pytest.raises(UserError, match=r'ollama@work was not saved: Set the `OLLAMA_BASE_URL`'):
        await login_command(['ollama@work'], codex=CodexAuth(Console(file=io.StringIO())))
    assert load_credentials(account='ollama@work') is None
    assert 'OLLAMA_WORK' not in load_keys(), 'a key the provider rejects is not saved in /keys'
    # With the server configured, the same sign-in is saved and runs.
    monkeypatch.setenv('OLLAMA_BASE_URL', 'http://localhost:11434/v1')
    assert (await login_command(['ollama@work'], codex=CodexAuth(Console(file=io.StringIO())))).startswith(
        'ollama@work connected'
    )
    assert key_profiles.model('ollama@work:llama3').model_name == 'llama3'


def test_a_gateway_profile_keeps_the_gateway_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('PYDANTIC_AI_GATEWAY_API_KEY', raising=False)
    save_credentials(account='gateway/openai@work', value=json.dumps({'token': 'pylf_v1_us_work'}))
    model = key_profiles.model('gateway/openai@work:gpt-5')
    assert isinstance(model, OpenAIResponsesModel)
    assert model.client.api_key == 'pylf_v1_us_work'
    assert 'api.openai.com' not in str(model.client.base_url)
    assert 'gateway' in str(model.client.base_url)


async def test_core_providers_need_a_profile_and_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    codex = CodexAuth(Console(file=io.StringIO()))
    with pytest.raises(ValueError, match=r'^Usage: /login'):
        await login_command(['openai'], codex=codex)  # the default profile keeps core's environment variables
    for name in ('snowflake@work', 'grok@work'):  # no API key, or no such provider
        with pytest.raises(ValueError, match=r'^Usage: /login'):
            await login_command([name], codex=codex)
    assert key_profiles.supports('openrouter', profile=None)
    with pytest.raises(UserError, match='snowflake has no profiles; only providers that sign in with an API key'):
        key_profiles.model('snowflake@work:x')
    with pytest.raises(UserError, match='snowflake has no profiles'):
        key_profiles.build_provider('snowflake', key='sk-x')
    with pytest.raises(UserError, match=r'openai@work is not connected. Run /login openai@work.'):
        key_profiles.model('openai@work:gpt-5')
    # An empty or missing key would let the provider fall back to the environment's key.
    for stored in ('not json', '{}', '{"token": ""}'):
        save_credentials(account='openai@work', value=stored)
        with pytest.raises(UserError, match='Stored openai@work credentials are invalid'):
            key_profiles.model('openai@work:gpt-5')
    with pytest.raises(UserError, match=r'no longer exists\. Select a saved key again through /login openai@work'):
        save_key_connection(account='openai@work', token=KeyReference(name='GONE'), value='{}')


@pytest.mark.parametrize('provider', ['openrouter', 'openai-compatible', 'anthropic-compatible', 'vllm'])
@pytest.mark.parametrize('cancel', [False, True])
async def test_connection_profiles_reuse_the_connection_prompt(
    monkeypatch: pytest.MonkeyPatch, provider: str, *, cancel: bool
) -> None:
    shell = Console(file=io.StringIO())

    async def openrouter_prompt(*, console: Console, account: str) -> openrouter.Connection | None:
        assert console is shell, 'the sign-in prints through the shell console, into the transcript'
        assert account == 'openrouter@lab'
        return None if cancel else openrouter.Connection(token=SecretStr('or-key'))

    async def compatible_prompt(name: str, *, account: str) -> compatible.Connection | None:
        assert name == ('anthropic-compatible' if provider == 'anthropic-compatible' else 'openai-compatible')
        assert account == f'{provider}@lab', 'a typed token is saved under the profile key name'
        return None if cancel else compatible.Connection(url='http://lab:8000/v1', token=SecretStr('lab-key'))

    monkeypatch.setattr(openrouter, 'prompt_connection', openrouter_prompt)
    monkeypatch.setattr(compatible, 'prompt_connection', compatible_prompt)
    message = await login_command([f'{provider}@lab'], codex=CodexAuth(shell))
    if cancel:
        assert message == 'Sign-in cancelled.'
        assert isinstance(message, SignInCancelled)
        return
    assert message.startswith(f'{provider}@lab connected')
    assert load_credentials(account=provider) is None
    build = openrouter.model if provider == 'openrouter' else compatible.model
    built = build(f'{provider}@lab:openai/x')
    assert isinstance(built, AnthropicModel if provider == 'anthropic-compatible' else OpenAIChatModel)
    assert built.model_name == 'openai/x'
    assert isinstance(built.client, AsyncAnthropic | AsyncOpenAI)
    assert built.client.api_key == ('or-key' if provider == 'openrouter' else 'lab-key')


@pytest.mark.parametrize('provider', ['openrouter', 'openai-compatible', 'anthropic-compatible'])
async def test_a_connection_profiles_typed_key_is_saved_under_its_own_name(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """A profile's typed key is saved as `PROVIDER_PROFILE`. Not a VCR test: no provider request runs; the claim is local key naming and storage."""
    if provider == 'openrouter':
        script_command_dialogs(monkeypatch, [Type(text='lab-key')])
        method = iter(['down', 'enter'])
        monkeypatch.setattr(openrouter, 'menu_key', lambda: next(method))
    else:
        script_command_dialogs(
            monkeypatch, [Type(text='http://lab:8000/v1'), Pick(value='enter'), Type(text='lab-key')]
        )
    message = await login_command([f'{provider}@lab'], codex=CodexAuth(Console(file=io.StringIO())))
    assert message.startswith(f'{provider}@lab connected')
    name = f'{provider.replace("-", "_").upper()}_LAB'
    assert load_keys()[name].get_secret_value() == 'lab-key'
    build = openrouter.model if provider == 'openrouter' else compatible.model
    built = build(f'{provider}@lab:openai/x')
    assert isinstance(built.client, AsyncAnthropic if provider == 'anthropic-compatible' else AsyncOpenAI)
    assert built.client.api_key == 'lab-key'


@pytest.mark.parametrize('provider', ['openrouter', 'openai-compatible', 'anthropic-compatible', 'vllm'])
def test_connection_profile_errors_name_the_profile_login(provider: str) -> None:
    build = openrouter.model if provider == 'openrouter' else compatible.model
    with pytest.raises(UserError, match=f'Connect first through /login {provider}@lab'):
        build(f'{provider}@lab:x')
    save_credentials(account=f'{provider}@lab', value='not json')
    with pytest.raises(UserError, match=f'Reconfigure through /login {provider}@lab'):
        build(f'{provider}@lab:x')


def test_copilot_profiles_use_their_own_login() -> None:
    with pytest.raises(UserError, match='Run /login github-copilot@work'):
        github_copilot.token('github-copilot@work')
    connection = github_copilot.Connection(
        credentials=GitHubCopilotCredentials(access_token='work-token', token_type='bearer', scope=''),
        issued_at=time.time(),
    )
    save_credentials(account='github-copilot@work', value=connection.model_dump_json())
    model = github_copilot.model('github-copilot@work:gpt-5')
    assert model.model_name == 'gpt-5'
    assert model.client.api_key == 'work-token'


async def test_copilot_profile_login_saves_to_the_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    class Flow:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def start(self) -> object:
            return type('Authorization', (), {'verification_uri': 'https://github.com/login/device', 'user_code': 'C'})

        async def wait_for_authorization(self) -> GitHubCopilotCredentials:
            return GitHubCopilotCredentials(access_token='work-token', token_type='bearer', scope='')

    monkeypatch.setattr(github_copilot, 'GitHubCopilotOAuthFlow', Flow)
    message = await github_copilot.login(console=Console(file=io.StringIO()), account='github-copilot@work')
    assert message.startswith('GitHub login saved as github-copilot@work.')
    assert github_copilot.token('github-copilot@work') == 'work-token'
    assert load_credentials(account='github-copilot') is None


def fails(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelHTTPError(status_code=429, model_name='limited', body='usage limit reached')


async def test_a_chain_falls_back_from_a_limited_account(tmp_path: Path) -> None:
    def resolve_profile(name: str, profile: str) -> Model:
        return TestModel(custom_output_text=f'{profile} answered with {name}')

    providers = {
        'limited': ModelProvider(prefix='limited', resolve=lambda name: FunctionModel(fails)),
        'pooled': ModelProvider(prefix='pooled', resolve=echo, resolve_profile=resolve_profile),
    }
    models = resolver(tmp_path, providers)
    assert models.store is not None
    models.store.save_chain(name='pool', models=['limited:a', 'pooled@spare:b'])
    model = await models.resolve('chain:pool')
    assert isinstance(model, FallbackModel)
    result = await Agent(model).run('hello')
    assert result.output == 'spare answered with b'


def refuses(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[], finish_reason='content_filter')


async def test_a_chain_falls_back_from_a_refusal(tmp_path: Path) -> None:
    providers = {
        'strict': ModelProvider(prefix='strict', resolve=lambda name: FunctionModel(refuses)),
        'pooled': ModelProvider(prefix='pooled', resolve=echo),
    }
    models = resolver(tmp_path, providers)
    assert models.store is not None
    models.store.save_chain(name='pool', models=['strict:a', 'pooled:b'])
    result = await Agent(await models.resolve('chain:pool')).run('hello')
    assert result.output == 'b'


def echo(name: str) -> Model:
    return TestModel(custom_output_text=name)


async def fails_streaming(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise ModelHTTPError(status_code=429, model_name='limited', body='usage limit reached')
    yield ''  # pragma: no cover


def chain_session(tmp_path: Path, chains: dict[str, list[str]]) -> tuple[Session[None, str], list[Model], list[str]]:
    """A stock-agent session over `limited:NAME` models, which fail, and `pooled:NAME` ones, which answer `NAME`.

    Also returns every `limited` model resolved, and the names of the `limited` models requested, in order.
    """
    limited: list[Model] = []
    tried: list[str] = []

    def limit(name: str) -> Model:
        def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tried.append(name)
            return fails(messages, info)

        async def fail_streaming(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            tried.append(name)
            async for chunk in fails_streaming(messages, info):  # pragma: no branch
                yield chunk  # pragma: no cover

        limited.append(FunctionModel(fail, stream_function=fail_streaming))
        return limited[-1]

    providers = {
        'limited': ModelProvider(prefix='limited', resolve=limit),
        'pooled': ModelProvider(
            prefix='pooled', resolve=lambda name: TestModel(call_tools=[], custom_output_text=name)
        ),
    }
    models = resolver(tmp_path, providers)
    assert models.store is not None
    for name, members in chains.items():
        models.store.save_chain(name=name, models=members)
    session = Session(create_stock_agent(TestModel()), deps=None)
    session.resolve_model = models.resolve
    session.expand_model = models.expand
    return session, limited, tried


async def test_a_stock_agent_falls_back_only_on_the_sessions_selection(tmp_path: Path) -> None:
    """A delegated task on the model the session ran on falls back through the chain; one on another model does not."""
    session, limited, _ = chain_session(tmp_path, {'pool': ['limited:a', 'pooled:b']})
    session.model = 'chain:pool'
    assert (await session.prompt('hello')).output == 'b'
    # As delegated tasks run: on the session's model, and on a delegate's own option.
    assert (await session.agent.run('task', model=limited[0])).output == 'b'
    with pytest.raises(ModelHTTPError, match='usage limit reached'):
        await session.agent.run('task', model=FunctionModel(fails))


async def test_a_delegated_task_on_a_fallen_back_model_tries_the_rest(tmp_path: Path) -> None:
    """A task inheriting the model the session fell back to moves on to the models it skipped, not to that one again."""
    session, limited, tried = chain_session(tmp_path, {'pool': ['limited:a', 'limited:b', 'pooled:c']})
    session.model = 'chain:pool'
    assert (await session.prompt('hello')).output == 'c'
    assert tried == ['a', 'b']
    tried.clear()
    assert (await session.agent.run('task', model=limited[1])).output == 'c'
    assert tried == ['b', 'a']


async def test_a_new_chain_rebuilds_the_stock_agent(tmp_path: Path) -> None:
    """Choosing a chain, or another chain with the same first model, binds its own fallback for delegated tasks."""
    session, limited, _ = chain_session(tmp_path, {'one': ['limited:a', 'pooled:b'], 'two': ['limited:a', 'pooled:c']})
    session.model = 'pooled:z'
    assert (await session.prompt('hello')).output == 'z'
    single = session.agent
    session.model = 'chain:one'
    assert (await session.prompt('hello')).output == 'b'
    one = session.agent
    assert one is not single
    session.model = 'chain:two'
    assert (await session.prompt('hello')).output == 'c'
    assert session.agent is not one
    assert (await session.agent.run('task', model=limited[-1])).output == 'c'


async def test_switching_between_single_models_keeps_the_stock_agent() -> None:
    session = Session(create_stock_agent(TestModel()), deps=None)
    session.resolve_model = lambda name: TestModel(call_tools=[], custom_output_text=name)
    session.model = 'a:x'
    assert (await session.prompt('hello')).output == 'a:x'
    agent = session.agent
    session.model = 'a:y'
    assert (await session.prompt('hello')).output == 'a:y'
    assert session.agent is agent


async def test_a_chain_does_not_hide_a_profile_that_is_not_signed_in(tmp_path: Path) -> None:
    models = resolver(tmp_path, {'pooled': ModelProvider(prefix='pooled', resolve=echo)})
    assert models.store is not None
    models.store.save_chain(name='pool', models=['openai-codex@nobody:gpt-5', 'pooled:spare'])
    model = await models.resolve('chain:pool')
    # Loading the credentials fails before any HTTP request is made.
    with override_allow_model_requests(True):
        with pytest.raises(UserError, match=r'Codex is not connected\. Run /login openai-codex@nobody\.'):
            await Agent(model).run('hello')


async def test_first_run_without_codex_offers_other_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no credentials, the default Codex model names the other ways in instead of starting a Codex sign-in.

    Not a VCR test: loading the missing credentials fails before any provider request, so there is nothing to record.
    """

    async def no_login(*args: object, **kwargs: object) -> str:
        raise AssertionError('Codex sign-in started on its own')  # pragma: no cover

    monkeypatch.setattr(CodexAuth, 'login', no_login)
    models = resolver(tmp_path)
    model = await models.resolve(Settings().model or '')
    with override_allow_model_requests(True):
        with pytest.raises(UserError) as failed:
            await Agent(model).run('hello')
    assert str(failed.value) == snapshot(
        'Codex is not connected. Run /login openai-codex to sign in with ChatGPT, /login to see every other sign-in '
        '(such as github-copilot), or /model add to use another provider with an API key '
        '(saved with /keys or set in its environment variable).'
    )


async def test_resolver_reports_profile_problems(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = resolver(tmp_path, {'single': ModelProvider(prefix='single', resolve=echo)})
    with pytest.raises(UserError, match=r'No chain named missing\. Create one with /model chains\.'):
        await models.resolve('chain:missing')
    with pytest.raises(UserError, match='No chain named any'):
        await ModelResolver(console=Console(file=io.StringIO())).resolve('chain:any')
    with pytest.raises(UserError, match="openai@BAD:x: Profile 'BAD'"):
        await models.resolve('openai@BAD:x')
    with pytest.raises(UserError, match=r'single does not support profiles\. Use single:x\.'):
        await models.resolve('single@work:x')
    model = await models.resolve('single:x')
    assert isinstance(model, TestModel) and model.custom_output_text == 'x'
    assert await models.resolve('openai:gpt-5') == 'openai:gpt-5'  # the default profile stays core's

    def keyed(name: str) -> Model:
        return TestModel(custom_output_text=f'key profile {name}')

    monkeypatch.setattr(key_profiles, 'model', keyed)
    model = await models.resolve('openai@work:gpt-5')
    assert isinstance(model, TestModel) and model.custom_output_text == 'key profile openai@work:gpt-5'


def test_chains_and_profiles_take_their_model_settings(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='pool', models=['openai-codex@work:gpt-6-astra', 'anthropic:claude-sonnet-4-5'])
    assert settings_model(store.chains(), 'chain:pool') == 'openai-codex@work:gpt-6-astra'
    assert settings_model(store.chains(), 'chain:missing') == 'chain:missing'
    assert settings_model(store.chains(), 'openai:gpt-5') == 'openai:gpt-5'
    # A profile offers the same controls as its provider's default account.
    assert model_options(model='openai-codex@work:gpt-6-astra') == model_options(model='openai-codex:gpt-6-astra')
    assert 'anthropic_thinking_mode' in model_options(model='anthropic@work:claude-sonnet-4-5')
    for model in ('anthropic@work:claude-opus-5', 'anthropic-compatible:claude-opus-5'):
        with pytest.raises(ValueError, match='requires thinking for xhigh'):
            validate_model_options(
                model=model, form=ModelSettingsForm(anthropic_thinking_mode='disabled', anthropic_effort='xhigh')
            )
    check_installed('openai@work:gpt-5')

    context = CommandContext(
        settings=Settings(model='chain:pool'),
        store=store,
        apply_setting=lambda key, settings: None,
        settings_model=lambda model: settings_model(store.chains(), model),
    )
    # The chain runs with its first model's family defaults, under its own saved overrides.
    assert (context.model_settings('chain:pool') or {}).get('openai_reasoning_effort') == 'medium'
    source = ModelSettingsSource(store, 'chain:pool', settings_as=context.settings_model('chain:pool'))
    rows = {row.key: row for row in source.rows()}
    assert source.current(rows['codex_speed']) == 'ultrafast'
    assert source.current(rows['openai_reasoning_effort']) == 'medium'
    summary = model_settings_summary(store=store, model='chain:pool', settings_as=context.settings_model('chain:pool'))
    assert 'Reasoning' in summary


async def test_shell_runs_a_chain_of_codex_accounts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='pool', models=['openai-codex:test', 'openai-codex@work:test'])
    inputs(
        monkeypatch,
        [
            '/chain pool openai-codex:test',  # chains are made in the /model picker now
            '/model chain:pool',
            '/fast on',
            'hello',
            '/exit',
        ],
    )
    resolved: list[str] = []

    async def model(self: CodexAuth, name: str) -> OpenAICodexModel | TestModel:
        resolved.append(name)
        return TestModel(custom_output_text=f'{name} answered')

    monkeypatch.setattr(CodexAuth, 'model', model)
    output = io.StringIO()
    await chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='test', session_namer=False),
        store=store,
        console=Console(file=output, width=200),
    )
    text = output.getvalue()
    assert 'Usage: /model chains. Create, edit, rename, and delete fallback chains in its picker.' in text
    assert 'Codex speed fast for chain:pool' in text
    assert 'openai-codex:test answered' in text
    # `ModelFallback` resolves a later model only once the run falls back to it.
    assert resolved == ['openai-codex:test']
    assert store.model_settings('chain:pool') == {'codex_speed': 'fast', 'service_tier': 'priority'}


@pytest.mark.parametrize('stock', [False, True])
async def test_shell_chain_falls_back_with_its_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stock: bool
) -> None:
    """A stock agent binds `ModelFallback` itself, so its delegated tasks fall back too; another agent gets it per run."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_chain(name='pool', models=['openai-codex:test', 'openai-codex@work:test'])
    inputs(monkeypatch, ['/model chain:pool', '/fast on', 'hello', '/exit'])
    tiers: list[tuple[str, object]] = []

    async def model(self: CodexAuth, name: str) -> FunctionModel:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            tiers.append((name, (info.model_settings or {}).get('openai_service_tier')))
            if name == 'openai-codex:test':
                raise ModelHTTPError(status_code=429, model_name=name, body='usage limit reached')
            yield f'{name} answered'

        return FunctionModel(stream_function=stream)

    monkeypatch.setattr(CodexAuth, 'model', model)
    output = io.StringIO()
    await chat(
        create_stock_agent(TestModel()) if stock else Agent(TestModel()),
        deps=None,
        settings=Settings(model='test', session_namer=False),
        store=store,
        console=Console(file=output, width=200),
    )
    assert 'openai-codex@work:test answered' in output.getvalue()
    assert tiers == [('openai-codex:test', 'priority'), ('openai-codex@work:test', 'priority')]


def test_key_users_cover_profile_connections(store: SettingsStore) -> None:
    save_key(name='SHARED', value='sk-shared')
    value = json.dumps({'token': {'name': 'SHARED'}})
    save_key_connection(account='anthropic@work', token=KeyReference(name='SHARED'), value=value)
    save_credentials(account='openai-codex@work', value=CREDENTIALS_JSON)
    save_key_connection(account='gateway/openai@work', token=KeyReference(name='SHARED'), value=value)
    # A gateway profile is one file beside the others, so it is found like them.
    assert credentials_path(account='gateway/openai@work').parent == credentials_path(account='openai').parent
    assert profile_accounts() == ['anthropic@work', 'gateway/openai@work', 'openai-codex@work']
    assert key_users(name='SHARED', store=store) == ['anthropic@work', 'gateway/openai@work']


CREDENTIALS_JSON = json.dumps({'access_token': 'a', 'refresh_token': 'r', 'account_id': 'x'})


def test_plugins_cannot_take_the_chain_prefix() -> None:
    with pytest.raises(ValueError, match='Pax already runs'):
        ModelProvider(prefix='chain', resolve=echo)

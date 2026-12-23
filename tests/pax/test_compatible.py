"""OpenAI- and Anthropic-compatible connections without network or real credentials."""

from pathlib import Path
from typing import cast

import httpx
import httpx2
import pytest
from anthropic import AsyncAnthropic
from pydantic import JsonValue, SecretStr

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ThinkingPart, UserPromptPart
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.providers.vllm import VLLMProvider
from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.config.api_keys import KeyReference
from pydantic_ai_pax.config.credential_store import save_credentials
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import compatible, connections
from pydantic_ai_pax.models.connections import save_token_connection
from pydantic_ai_pax.ui.menus.model_menu import ModelSettingsSource, open_add_model_menu
from tests.pax.dialog_script import Back, Pick, Type, script_command_dialogs
from tests.pax.menu_script import QUIET, make_context


def first(names: list[str], *, label: str) -> str:
    return names[0]


async def no_prompt(provider: str) -> None:
    return None


@pytest.mark.parametrize('token', ['', 'test-secret'])
async def test_discovery(token: str) -> None:
    def response(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == 'http://localhost:8000/v1/models'
        assert request.headers.get('authorization') == (f'Bearer {token}' if token else None)
        return httpx.Response(200, json={'data': [{'id': 'b'}, {'id': 'a'}, {'id': 'a'}]})

    served = await compatible.discover(
        compatible.Connection(url='http://localhost:8000', token=SecretStr(token)),
        transport=httpx.MockTransport(response),
    )
    assert served == {'a': compatible.ServedModel(id='a'), 'b': compatible.ServedModel(id='b')}
    assert list(served) == ['a', 'b'], 'the picker lists them sorted'


@pytest.mark.parametrize('status', [401, 302, 200])
async def test_discovery_failure(status: int) -> None:
    with pytest.raises(UserError):
        await compatible.discover(
            compatible.Connection(url='http://localhost:8000/v1'),
            transport=httpx.MockTransport(lambda request: httpx.Response(status, json={'data': []})),
        )


def test_url_and_credentials() -> None:
    with pytest.raises(UserError, match='valid HTTP'):
        compatible.api_url('not-a-url')
    for url in ('http://user:pass@host', 'https://host?token=x', 'https://host#fragment'):
        with pytest.raises(ValueError):
            compatible.api_url(url)
    with pytest.raises(UserError, match='Connect first'):
        compatible.model('openai-compatible:test')
    save_token_connection(
        compatible.Connection(url='http://localhost:8000', token=SecretStr('test-token')), account='openai-compatible'
    )
    assert compatible.model('openai-compatible:my/model').model_name == 'my/model'
    save_token_connection(compatible.Connection(url='http://localhost:8000'), account='openai-compatible')
    assert compatible.model('openai-compatible:anonymous').model_name == 'anonymous'


@pytest.mark.parametrize('outcome', ['ok', 'cancel', 'back'])
async def test_connect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    context, _ = make_context(tmp_path)
    dialogs = script_command_dialogs(
        monkeypatch,
        [Back()]
        if outcome == 'back'
        else [Type(text='http://localhost:8000'), Pick(value='enter'), Type(text='secret')],
    )

    async def discovery(connection: compatible.Connection, *, provider: str) -> dict[str, compatible.ServedModel]:
        return {'my/model': compatible.ServedModel(id='my/model')}

    monkeypatch.setattr(compatible, 'discover', discovery)

    def choose(names: list[str], *, label: str) -> str | None:
        return None if outcome == 'cancel' else names[0]

    monkeypatch.setattr(connections, 'choose_discovered_model', choose)
    result = await compatible.connect(context, 'openai-compatible')
    assert result == ('Saved model. Applied.' if outcome == 'ok' else 'Connection cancelled.')
    assert [asked.secret for asked in dialogs.asked] == ([False] if outcome == 'back' else [False, False, True])
    if outcome != 'ok':
        assert api_keys.load_keys() == {}, 'a typed token is saved only with a chosen model'
    if outcome == 'ok':
        assert context.settings.model == 'openai-compatible:my/model'
        assert api_keys.load_keys()['OPENAI_COMPATIBLE'].get_secret_value() == 'secret'


async def test_prompt_connection_validates_url_inline(monkeypatch: pytest.MonkeyPatch) -> None:
    script_command_dialogs(monkeypatch, [Type(text='not-a-url')])
    with pytest.raises(AssertionError, match='Enter a valid HTTP\\(S\\) server URL'):
        await compatible.prompt_connection('openai-compatible')


@pytest.mark.parametrize('action', ['browse', 'configure', None])
async def test_saved_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str | None) -> None:
    context, _ = make_context(tmp_path)
    connection = compatible.Connection(url='http://localhost:8000', token=SecretStr('test'))
    save_token_connection(connection, account='openai-compatible')

    def pick(provider: str) -> str | None:
        return action

    monkeypatch.setattr(connections, 'connection_action', pick)

    async def prompt(provider: str) -> compatible.Connection:
        assert action == 'configure'
        return connection

    async def discovery(saved: compatible.Connection, *, provider: str) -> dict[str, compatible.ServedModel]:
        assert saved == connection
        return {'my/model': compatible.ServedModel(id='my/model')}

    monkeypatch.setattr(compatible, 'prompt_connection', prompt)
    monkeypatch.setattr(compatible, 'discover', discovery)
    monkeypatch.setattr(connections, 'choose_discovered_model', first)
    assert await compatible.connect(context, 'openai-compatible') == (
        'Connection cancelled.' if action is None else 'Saved model. Applied.'
    )


async def test_provider_menu_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    keys = iter(['/', *'openai-com', 'enter', '/', *'anthropic-com', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(keys))
    results = iter(['Connection cancelled.', 'Saved model. Applied.'])
    providers: list[str] = []

    async def connect(context: object, provider: str) -> str:
        providers.append(provider)
        return next(results)

    monkeypatch.setattr(compatible, 'connect', connect)
    assert await open_add_model_menu(context, console=QUIET) == 'Saved model. Applied.'
    assert providers == ['openai-compatible', 'anthropic-compatible']


async def test_corrupt_connection_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)

    def invalid(*, account: str) -> str:
        return 'invalid'

    for module in (compatible, connections):
        monkeypatch.setattr(module, 'load_credentials', invalid)
    with pytest.raises(UserError, match='Stored connection'):
        compatible.model('openai-compatible:test')

    monkeypatch.setattr(compatible, 'prompt_connection', no_prompt)
    assert await compatible.connect(context, 'openai-compatible') == 'Connection cancelled.'


async def test_invalid_discovery() -> None:
    with pytest.raises(UserError, match='invalid model list'):
        await compatible.discover(
            compatible.Connection(url='http://localhost:8000', token=SecretStr('test')),
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={'broken': True})),
        )


async def test_broken_manifest_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)

    def broken(*, account: str) -> str:
        raise UserError('Broken manifest')

    monkeypatch.setattr(compatible, 'load_credentials', broken)
    monkeypatch.setattr(compatible, 'prompt_connection', no_prompt)
    assert await compatible.connect(context, 'openai-compatible') == 'Connection cancelled.'


COMPLETION = {
    'id': 'chatcmpl-1',
    'object': 'chat.completion',
    'created': 0,
    'model': 'my/model',
    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'hello'}, 'finish_reason': 'stop'}],
}


def gateway_model(
    monkeypatch: pytest.MonkeyPatch, statuses: list[int], delays: list[float], headers: dict[str, str] | None = None
) -> OpenAIChatModel:
    """The saved connection's client, answering with `statuses` in turn and recording backoff without sleeping."""
    save_token_connection(
        compatible.Connection(url='http://localhost:8000', token=SecretStr('test-token')), account='openai-compatible'
    )
    calculate = compatible.RetryingClient._calculate_retry_timeout  # pyright: ignore[reportPrivateUsage]

    def no_wait(self: compatible.RetryingClient, *args: object, **kwargs: object) -> float:
        delays.append(calculate(self, *args, **kwargs))  # pyright: ignore[reportArgumentType]
        return 0

    monkeypatch.setattr(compatible.RetryingClient, '_calculate_retry_timeout', no_wait)
    replies = iter(statuses)

    def respond(request: httpx2.Request) -> httpx2.Response:
        status = next(replies)
        body = COMPLETION if status == 200 else {'error': f'http_{status}', 'detail': {'error': 'invalid_api_key'}}
        return httpx2.Response(status, json=body, headers=headers)

    client = compatible.model('openai-compatible:my/model').client
    assert isinstance(client, compatible.RetryingClient)
    assert client.max_retries == compatible.MAX_RETRIES
    mocked = client.with_options(http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)))
    return OpenAIChatModel('my/model', provider=OpenAICompatibleProvider('openai-compatible', openai_client=mocked))


@pytest.mark.usefixtures('allow_model_requests')
async def test_gateway_403_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gateway 403 under load cannot be recorded on demand, so a mock transport plays the status sequence."""
    delays: list[float] = []
    model = gateway_model(monkeypatch, [403, 500, 200], delays)
    assert (await Agent(model).run('hi')).output == 'hello'
    assert len(delays) == 2
    assert 0.375 <= delays[0] <= 0.5 < 0.75 <= delays[1] <= 1


@pytest.mark.parametrize(('status', 'headers'), [(401, None), (403, {'x-should-retry': 'false'})])
@pytest.mark.usefixtures('allow_model_requests')
async def test_not_retried(monkeypatch: pytest.MonkeyPatch, status: int, headers: dict[str, str] | None) -> None:
    """Mocked like the test above: a 401, or a 403 the server marks as final, fails on the first response."""
    delays: list[float] = []
    model = gateway_model(monkeypatch, [status], delays, headers)
    with pytest.raises(ModelHTTPError) as error:
        await Agent(model).run('hi')
    assert error.value.status_code == status
    assert delays == []


@pytest.mark.usefixtures('allow_model_requests')
async def test_403_retries_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked like the tests above: a key that keeps getting 403 fails after `MAX_RETRIES` retries."""
    delays: list[float] = []
    model = gateway_model(monkeypatch, [403] * (compatible.MAX_RETRIES + 1), delays)
    with pytest.raises(ModelHTTPError) as error:
        await Agent(model).run('hi')
    assert error.value.status_code == 403
    assert len(delays) == compatible.MAX_RETRIES


async def test_provider_owns_its_http_client() -> None:
    """Checks the client lifecycle, without sending a request."""
    save_token_connection(compatible.Connection(url='http://localhost:8000'), account='openai-compatible')
    model = compatible.model('openai-compatible:my/model')
    async with model:
        pass
    assert model.client.is_closed()


async def test_discovery_keeps_the_served_context_length() -> None:
    def response(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                'data': [
                    {'id': 'base', 'max_model_len': 131072},
                    {'id': 'proxy', 'context_length': 262144},
                    {'id': 'both', 'max_model_len': 65536, 'context_length': 262144},
                    {'id': 'fallback', 'max_model_len': 0, 'context_length': 195000},
                    {'id': 'bool', 'max_model_len': True, 'context_length': False},
                    {'id': 'lora'},
                    {'id': 'odd', 'max_model_len': '32k', 'context_length': '64k'},
                ]
            },
        )

    served = await compatible.discover(
        compatible.Connection(url='http://localhost:8000'), transport=httpx.MockTransport(response)
    )
    assert {name: model.context_window for name, model in served.items()} == {
        'base': 131072,
        'bool': None,
        'both': 65536,
        'fallback': 195000,
        'lora': None,
        'odd': None,
        'proxy': 262144,
    }


@pytest.mark.parametrize(
    ('served', 'saved', 'expected'),
    [(131072, None, 131072), (None, None, None), (0, None, None), (131072, 32_000, 32_000)],
)
async def test_connect_defaults_the_context_window_from_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, served: int | None, saved: int | None, expected: int | None
) -> None:
    """The served length becomes the saved window unless one is saved; the settings row can still clear it."""
    context, _ = make_context(tmp_path)
    if saved is not None:
        context.store.save_model_settings('openai-compatible:my/model', {'context_window': saved})

    async def prompt(provider: str) -> compatible.Connection:
        return compatible.Connection(url='http://localhost:8000')

    async def discovery(connection: compatible.Connection, *, provider: str) -> dict[str, compatible.ServedModel]:
        return {'my/model': compatible.ServedModel(id='my/model', context_length=served)}

    monkeypatch.setattr(compatible, 'prompt_connection', prompt)
    monkeypatch.setattr(compatible, 'discover', discovery)
    monkeypatch.setattr(connections, 'choose_discovered_model', first)
    assert await compatible.connect(context, 'openai-compatible') == 'Saved model. Applied.'
    assert context.store.model_settings('openai-compatible:my/model').get('context_window') == expected
    source = ModelSettingsSource(context.store, 'openai-compatible:my/model')
    source.reset(next(row for row in source.rows() if row.key == 'context_window'))
    assert 'context_window' not in context.store.model_settings('openai-compatible:my/model')


async def test_discovery_keeps_declared_reasoning_efforts() -> None:
    """A server's `reasoning` block is kept as declared; one that does not validate is dropped, not rejected."""

    def response(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                'data': [
                    {
                        'id': 'declared',
                        'context_length': 212144,
                        'reasoning': {'supported_efforts': ['max', 'high', 'low', 'none'], 'default_effort': 'high'},
                    },
                    {'id': 'garbage', 'reasoning': 'yes'},
                    {'id': 'odd-efforts', 'reasoning': {'supported_efforts': 'high'}},
                    {'id': 'plain'},
                ]
            },
        )

    served = await compatible.discover(
        compatible.Connection(url='http://localhost:8000'), transport=httpx.MockTransport(response)
    )
    assert served['declared'].reasoning == compatible.Reasoning(
        supported_efforts=['max', 'high', 'low', 'none'], default_effort='high'
    )
    assert served['declared'].context_window == 212144
    assert served['garbage'].reasoning is None
    assert served['odd-efforts'].reasoning is None
    assert served['plain'].reasoning is None


@pytest.mark.parametrize(
    ('supported', 'saved', 'expected'),
    [
        (['max', 'high', 'low', 'none'], None, ['high', 'low', 'max', 'none']),
        (['high', 'ultra'], None, ['high']),
        (['high'], ['medium'], ['medium']),
    ],
)
async def test_connect_saves_declared_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    supported: list[str],
    saved: JsonValue,
    expected: list[str],
) -> None:
    """Declared efforts become the model's saved defaults, filtered to core's vocabulary, unless one is saved."""
    context, _ = make_context(tmp_path)
    if saved is not None:
        context.store.save_model_settings('openai-compatible:my/model', {'reasoning_efforts': saved})

    async def prompt(provider: str) -> compatible.Connection:
        return compatible.Connection(url='http://localhost:8000')

    async def discovery(connection: compatible.Connection, *, provider: str) -> dict[str, compatible.ServedModel]:
        reasoning = compatible.Reasoning(supported_efforts=supported)
        return {'my/model': compatible.ServedModel(id='my/model', reasoning=reasoning)}

    monkeypatch.setattr(compatible, 'prompt_connection', prompt)
    monkeypatch.setattr(compatible, 'discover', discovery)
    monkeypatch.setattr(connections, 'choose_discovered_model', first)
    assert await compatible.connect(context, 'openai-compatible') == 'Saved model. Applied.'
    assert context.store.model_settings('openai-compatible:my/model').get('reasoning_efforts') == expected


def test_model_pins_declared_efforts() -> None:
    """Declared efforts pin the profile so core clamps `thinking` to them; an undeclared server keeps defaults."""
    save_token_connection(compatible.Connection(url='http://localhost:8000'), account='openai-compatible')
    plain = compatible.model('openai-compatible:my/model')
    assert plain.profile.get('may_tokenize_special_tokens_in_content') is True
    assert 'openai_reasoning_efforts' not in plain.profile
    declared = compatible.model('openai-compatible:my/model', reasoning_efforts=['none', 'low', 'high', 'max'])
    pinned = cast('dict[str, object]', declared.profile)['openai_reasoning_efforts']
    assert pinned == frozenset({'none', 'low', 'high', 'max'})


async def test_saved_vllm_connection_keeps_working_and_migrates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: SettingsStore
) -> None:
    """A connection saved as `vllm` before the rename still runs `vllm:` models and becomes `openai-compatible`'s."""
    context, _ = make_context(tmp_path)
    api_keys.save_key(name='LAB_KEY', value='lab-secret')
    with pytest.raises(UserError, match=r'/model add > openai-compatible, then use openai-compatible:my/model'):
        compatible.model('vllm:my/model')
    save_credentials(account='vllm', value='{"url": "http://lab:8000/v1", "token": {"name": "LAB_KEY"}}')
    legacy = compatible.model('vllm:my/model')
    assert isinstance(legacy, OpenAIChatModel)
    assert (legacy.system, legacy.base_url, legacy.client.api_key) == (
        'vllm',
        'http://lab:8000/v1/',
        'lab-secret',
    )
    vllm = VLLMProvider(base_url='http://lab:8000/v1', api_key='lab-secret')
    assert legacy.profile == OpenAIChatModel('my/model', provider=vllm).profile

    async def discovery(connection: compatible.Connection, *, provider: str) -> dict[str, compatible.ServedModel]:
        assert connection.token == KeyReference(name='LAB_KEY')
        return {'my/model': compatible.ServedModel(id='my/model')}

    def browse(provider: str) -> str:
        return 'browse'

    monkeypatch.setattr(connections, 'connection_action', browse)
    monkeypatch.setattr(compatible, 'discover', discovery)
    monkeypatch.setattr(connections, 'choose_discovered_model', first)
    assert await compatible.connect(context, 'openai-compatible') == 'Saved model. Applied.'
    assert context.settings.model == 'openai-compatible:my/model'
    migrated = compatible.model('openai-compatible:my/model')
    assert isinstance(migrated, OpenAIChatModel)
    assert migrated.client.api_key == 'lab-secret'
    # Only the deprecated `vllm:` prefix keeps vLLM's profile (#17828).
    server = OpenAICompatibleProvider('openai-compatible', base_url='http://lab:8000/v1', api_key='lab-secret')
    assert migrated.profile == OpenAIChatModel('my/model', provider=server).profile != legacy.profile
    # A self-hosted server may serve an open-weight model under a closed model's name.
    assert compatible.model('openai-compatible:gpt-4o').profile.get('may_tokenize_special_tokens_in_content') is True
    assert api_keys.key_users(name='LAB_KEY', store=store) == ['openai-compatible', 'vllm']


@pytest.mark.parametrize('token', ['', 'test-secret'])
async def test_anthropic_discovery(token: str) -> None:
    def response(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == 'http://localhost:8000/v1/models?limit=1000'
        assert request.headers['anthropic-version'] == '2023-06-01'
        assert request.headers.get('x-api-key') == (token or None)
        assert 'authorization' not in request.headers
        return httpx.Response(200, json={'data': [{'id': 'glm-5.3', 'type': 'model'}], 'has_more': False})

    connection = compatible.Connection(url='http://localhost:8000', token=SecretStr(token))
    transport = httpx.MockTransport(response)
    served = await compatible.discover(connection, provider='anthropic-compatible', transport=transport)
    assert served == {'glm-5.3': compatible.ServedModel(id='glm-5.3')}


def test_anthropic_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'never-sent')
    with pytest.raises(UserError, match='Connect first through /model add > anthropic-compatible'):
        compatible.model('anthropic-compatible:glm-5.3')
    save_token_connection(compatible.Connection(url='http://localhost:8000'), account='anthropic-compatible')
    built = compatible.model('anthropic-compatible:glm-5.3')
    assert isinstance(built, AnthropicModel)
    assert isinstance(built.client, AsyncAnthropic)
    assert (built.model_name, built.base_url, built.client.api_key) == (
        'glm-5.3',
        'http://localhost:8000',
        'not-required',
    )
    assert (
        compatible.model('anthropic-compatible:x', base_url='https://gw.example/v1/').base_url == 'https://gw.example'
    )
    monkeypatch.setenv('ANTHROPIC_CUSTOM_HEADERS', 'Authorization: Bearer gateway-token')
    with pytest.raises(UserError, match='Unset ANTHROPIC_CUSTOM_HEADERS'):
        compatible.model('anthropic-compatible:glm-5.3')


@pytest.mark.parametrize(('recorded_on', 'replayed'), [('anthropic-compatible:glm-5.3', False), ('anthropic', True)])
@pytest.mark.usefixtures('allow_model_requests')
async def test_anthropic_compatible_thinking_stays_off_anthropic(recorded_on: str, *, replayed: bool) -> None:
    """Signed thinking from a compatible server is not sent to Anthropic, unlike Anthropic's own."""
    save_token_connection(compatible.Connection(url='http://localhost:8000'), account='anthropic-compatible')
    server = compatible.model('anthropic-compatible:glm-5.3')
    assert (server.system, server.canonical_system) == ('anthropic-compatible', 'anthropic-compatible')
    system = server.system if recorded_on != 'anthropic' else 'anthropic'
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(
            parts=[ThinkingPart('hmm', signature='sig', provider_name=system), TextPart('hello')],
            provider_name=system,
            canonical_system=system,
        ),
    ]
    bodies: list[bytes] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        bodies.append(request.content)
        return httpx2.Response(400, json={'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'x'}})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    anthropic = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='key', http_client=client))
    with pytest.raises(ModelHTTPError):  # Only the request matters.
        await Agent(anthropic).run('again', message_history=history)
    assert (b'"signature":"sig"' in bodies[0].replace(b' ', b'')) is replayed

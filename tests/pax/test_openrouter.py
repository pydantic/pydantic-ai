"""Private-server discovery without network or real credentials."""

from io import StringIO
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr
from rich.console import Console

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config.api_keys import load_keys, save_key
from pydantic_ai_pax.models import connections, openrouter
from pydantic_ai_pax.models.connections import save_token_connection
from pydantic_ai_pax.ui.menus.model_menu import open_add_model_menu
from tests.pax.dialog_script import Answer, Back, Confirm, Pick, Type, script_command_dialogs
from tests.pax.menu_script import QUIET, make_context


@pytest.mark.parametrize('token', ['test-secret'])
async def test_discovery(token: str) -> None:
    def response(request: httpx.Request) -> httpx.Response:
        assert str(request.url) in ('https://openrouter.ai/api/v1/models', 'https://openrouter.ai/api/v1/key')
        assert request.headers.get('authorization') == (f'Bearer {token}' if token else None)
        return httpx.Response(200, json={'data': [{'id': 'b'}, {'id': 'a'}, {'id': 'a'}]})

    assert await openrouter.discover(
        openrouter.Connection(token=SecretStr(token)), transport=httpx.MockTransport(response)
    ) == ['a', 'b']


@pytest.mark.parametrize('status', [401, 302, 200])
async def test_discovery_failure(status: int) -> None:
    with pytest.raises(UserError):
        await openrouter.discover(
            openrouter.Connection(token=SecretStr('test-token')),
            transport=httpx.MockTransport(lambda request: httpx.Response(status, json={'data': []})),
        )


def test_url_and_credentials() -> None:
    with pytest.raises(UserError, match='Connect first'):
        openrouter.model('openrouter:test')
    save_token_connection(openrouter.Connection(token=SecretStr('test-token')), account='openrouter')
    assert openrouter.model('openrouter:my/model').model_name == 'my/model'


def test_authentication_menu_surfaces_keys(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    keys = iter(['down', 'enter'])
    monkeypatch.setattr(openrouter, 'menu_key', lambda: next(keys))
    result = openrouter.authentication_menu().run()
    assert result.item is not None and result.item.value == 'key'
    assert result.item.label == 'Use or enter API key'
    rendered = capsys.readouterr().out
    assert 'Use or enter API key' in rendered
    assert '/keys' in rendered


@pytest.mark.parametrize('outcome', ['ok', 'cancel', 'back', 'args', 'empty'])
async def test_connect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    context, _ = make_context(tmp_path)
    answers: dict[str, list[Answer]] = {'back': [Back()], 'args': [], 'empty': [Type(text='  ')]}
    dialogs = script_command_dialogs(monkeypatch, answers.get(outcome, [Type(text='secret')]))

    async def discovery(connection: openrouter.Connection) -> list[str]:
        return ['my/model']

    keys = iter(['down', 'enter'])
    monkeypatch.setattr(openrouter, 'menu_key', lambda: next(keys))
    monkeypatch.setattr(openrouter, 'discover', discovery)

    def choose(names: list[str], *, label: str) -> str | None:
        return None if outcome == 'cancel' else names[0]

    monkeypatch.setattr(connections, 'choose_discovered_model', choose)
    if outcome == 'args':
        with pytest.raises(ValueError, match='Usage'):
            await openrouter.connect(context, ['secret'], console=QUIET)
    elif outcome == 'empty':
        with pytest.raises(ValueError, match='An OpenRouter API key is required'):
            await openrouter.connect(context, [], console=QUIET)
    else:
        result = await openrouter.connect(context, [], console=QUIET)
        assert result == ('Saved model. Applied.' if outcome == 'ok' else 'Connection cancelled.')
        assert [asked.secret for asked in dialogs.asked] == [True]
        if outcome == 'ok':
            assert context.settings.model == 'openrouter:my/model'
            assert openrouter.model('openrouter:my/model').client.api_key == 'secret'


@pytest.mark.parametrize('existing', [None, 'old-key'])
async def test_a_typed_key_is_not_saved_when_no_model_is_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: str | None
) -> None:
    """Not a VCR test: discovery is stubbed; the claim is that `/keys` is unchanged when the model choice is cancelled."""
    context, _ = make_context(tmp_path)
    if existing is None:
        answers: list[Answer] = [Type(text='typo-key')]
    else:
        save_key(name='OPENROUTER', value=existing)
        answers = [Pick(value='enter'), Type(text='typo-key'), Confirm(yes=True)]
    script_command_dialogs(monkeypatch, answers)
    keys = iter(['down', 'enter'])
    monkeypatch.setattr(openrouter, 'menu_key', lambda: next(keys))

    async def discovery(connection: openrouter.Connection) -> list[str]:
        return ['my/model']

    monkeypatch.setattr(openrouter, 'discover', discovery)

    def no_choice(names: list[str], *, label: str) -> str | None:
        return None

    monkeypatch.setattr(connections, 'choose_discovered_model', no_choice)
    assert await openrouter.connect(context, [], console=QUIET) == 'Connection cancelled.'
    assert {name: key.get_secret_value() for name, key in load_keys().items()} == (
        {} if existing is None else {'OPENROUTER': existing}
    )


@pytest.mark.parametrize('action', ['browse', 'configure', None])
async def test_saved_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str | None) -> None:
    context, _ = make_context(tmp_path)
    connection = openrouter.Connection(token=SecretStr('test'))
    save_token_connection(connection, account='openrouter')

    def pick(provider: str) -> str | None:
        return action

    monkeypatch.setattr(connections, 'connection_action', pick)

    async def prompt(*, console: Console) -> openrouter.Connection:
        assert action == 'configure'
        return connection

    async def discovery(saved: openrouter.Connection) -> list[str]:
        assert saved == connection
        return ['my/model']

    def choose(names: list[str], *, label: str) -> str:
        return names[0]

    monkeypatch.setattr(openrouter, 'prompt_connection', prompt)
    monkeypatch.setattr(openrouter, 'discover', discovery)
    monkeypatch.setattr(connections, 'choose_discovered_model', choose)
    assert await openrouter.connect(context, [], console=QUIET) == (
        'Connection cancelled.' if action is None else 'Saved model. Applied.'
    )


async def test_provider_menu_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)
    keys = iter(['/', *'openrouter', 'enter', '/', *'openrouter', 'enter'])
    monkeypatch.setattr('pydantic_ai_pax.ui.menus.model_menu.menu_key', lambda: next(keys))
    results = iter(['Connection cancelled.', 'Saved model. Applied.'])
    shell = Console(file=StringIO())

    async def connect(context: object, args: list[str], *, console: Console) -> str:
        assert console is shell, 'the sign-in prints through the shell console, into the transcript'
        return next(results)

    monkeypatch.setattr(openrouter, 'connect', connect)
    assert await open_add_model_menu(context, console=shell) == 'Saved model. Applied.'


async def test_corrupt_connection_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)

    def invalid(*, account: str) -> str:
        return 'invalid'

    monkeypatch.setattr(connections, 'load_credentials', invalid)
    with pytest.raises(UserError, match='Stored connection'):
        openrouter.model('openrouter:test')

    async def prompt(*, console: Console) -> None:
        return None

    monkeypatch.setattr(openrouter, 'prompt_connection', prompt)
    assert await openrouter.connect(context, [], console=QUIET) == 'Connection cancelled.'


async def test_invalid_discovery() -> None:
    with pytest.raises(UserError, match='invalid model list'):
        await openrouter.discover(
            openrouter.Connection(token=SecretStr('test')),
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={'broken': True})),
        )


async def test_broken_manifest_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, _ = make_context(tmp_path)

    def broken(*, account: str) -> str:
        raise UserError('Broken manifest')

    async def prompt(*, console: Console) -> None:
        return None

    monkeypatch.setattr(connections, 'load_credentials', broken)
    monkeypatch.setattr(openrouter, 'prompt_connection', prompt)
    assert await openrouter.connect(context, [], console=QUIET) == 'Connection cancelled.'

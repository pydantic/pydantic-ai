"""Named secrets stay in credentials and are picked by label only."""

from pathlib import Path

import keyring
import pytest
from keyring.errors import NoKeyringError
from pydantic import SecretStr

from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UserError
from pydantic_ai_pax.commands import set_completions
from pydantic_ai_pax.config import api_keys
from pydantic_ai_pax.config.credential_store import credentials_path, load_credentials, save_credentials
from pydantic_ai_pax.models import compatible, openrouter
from pydantic_ai_pax.models.connections import save_token_connection
from pydantic_ai_pax.plugins.menus import Option
from pydantic_ai_pax.ui.menus import set_menu
from pydantic_ai_pax.ui.menus.dialogs import preview_width, wrap
from pydantic_ai_pax.ui.menus.key_picker import TypedKey
from tests.pax.dialog_script import Answer, Asked, Back, Pick, Type, script_command_dialogs
from tests.pax.menu_script import QUIET, make_context

DEPRECATED = r'`prompt_api_key` is deprecated, use `choose_key`'


class Prompt:
    def __init__(self, *, values: list[str | BaseException]) -> None:
        self.values = iter(values)
        self.labels: list[tuple[str, bool]] = []

    async def prompt_async(self, label: str, *, is_password: bool = False) -> str:
        self.labels.append((label, is_password))
        value = next(self.values)
        if isinstance(value, BaseException):
            raise value
        return value


def test_storage() -> None:
    assert api_keys.load_keys() == {}
    assert api_keys.save_key(name=' my_key ', value=' secret ') == 'Saved MY_KEY in the OS keyring.'
    api_keys.save_key(name='other', value='second')
    api_keys.save_key(name='my_key', value='replacement')
    keys = api_keys.load_keys()
    assert keys['MY_KEY'].get_secret_value() == 'replacement'
    assert keys['OTHER'].get_secret_value() == 'second'
    assert 'replacement' not in repr(keys)
    assert not credentials_path(account='api-keys').exists()
    assert 'api_key' in set_completions([])
    assert tuple(set_completions(['display.full_screen', ''])) == ('true', 'false')


@pytest.mark.parametrize('name', ['', '1KEY', 'bad-name', '../key', 'A B'])
def test_invalid_name(name: str) -> None:
    with pytest.raises(ValueError, match='Use letters'):
        api_keys.save_key(name=name, value='secret')
    assert not api_keys.load_keys()


def test_empty_and_corrupt() -> None:
    with pytest.raises(ValueError, match='required'):
        api_keys.save_key(name='KEY', value=' ')
    save_credentials(account='api-keys', value='{"KEY": ["do-not-leak"]}')
    with pytest.raises(UserError, match='Stored API keys') as error:
        api_keys.load_keys()
    assert 'do-not-leak' not in str(error.value)


def test_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(service: str, account: str) -> None:
        raise NoKeyringError

    monkeypatch.setattr(keyring, 'get_password', unavailable)
    result = api_keys.save_key(name='key', value='secret')
    path = credentials_path(account='api-keys')
    assert 'plaintext' in result and str(path) in result and 'secret' not in result
    assert path.stat().st_mode & 0o777 == 0o600
    assert api_keys.load_keys()['KEY'].get_secret_value() == 'secret'


@pytest.mark.parametrize('answer', [None, 'y', 'n'])
async def test_set_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str | None) -> None:
    context, _ = make_context(tmp_path)
    values: list[str | BaseException] = [' my_key ']
    if answer is not None:
        api_keys.save_key(name='MY_KEY', value='old')
        values.append(answer)
    values.append('new-secret')
    prompt = Prompt(values=values)
    monkeypatch.setattr(api_keys, 'PromptSession', lambda: prompt)
    result = await set_menu.set_command(context, ['api_key'])
    assert 'new-secret' not in result
    assert api_keys.load_keys()['MY_KEY'].get_secret_value() == ('old' if answer == 'n' else 'new-secret')
    if answer != 'n':
        assert prompt.labels[-1] == ('API key value for MY_KEY: ', True)
    assert await set_menu.set_command(context, ['display.thinking', 'false']) == 'Saved display.thinking. Applied.'
    with pytest.raises(ValueError, match='Usage'):
        await set_menu.set_command(context, ['api_key', 'secret'])


@pytest.mark.parametrize('values', [[EOFError()], ['key', KeyboardInterrupt()], ['key', EOFError()]])
async def test_entry_cancel(monkeypatch: pytest.MonkeyPatch, values: list[str | BaseException]) -> None:
    prompt = Prompt(values=values)
    monkeypatch.setattr(api_keys, 'PromptSession', lambda: prompt)
    assert await api_keys.set_api_key(args=[]) == 'API key entry cancelled.'
    assert not api_keys.load_keys()


@pytest.mark.parametrize(('answer', 'expected'), [(Type(text='manual'), 'manual'), (Back(), None)])
async def test_deprecated_prompt_without_saved_keys_asks_for_a_masked_value(
    monkeypatch: pytest.MonkeyPatch, answer: Answer, expected: str | None
) -> None:
    """The shim asks through the command dialogs. Not a VCR test: no provider request runs; the claim is the local prompt and warning."""
    dialogs = script_command_dialogs(monkeypatch, [answer])
    with pytest.warns(PydanticAIDeprecationWarning, match=DEPRECATED):
        assert await api_keys.prompt_api_key(prompt=Prompt(values=[]), label='Key') == expected  # pyright: ignore[reportDeprecated]
    [asked] = dialogs.asked
    assert (asked.kind, asked.title, asked.secret) == ('text', 'Key', True)
    assert not api_keys.load_keys(), 'a typed value is returned, not saved'


@pytest.mark.parametrize(
    ('answers', 'optional', 'expected'),
    [
        ([Pick(value='KEY')], False, 'saved-secret'),
        ([Pick(value='enter'), Type(text='manual')], False, 'manual'),
        ([Pick(value='none')], True, ''),
        ([Back()], False, None),
        ([Pick(value='enter'), Back()], True, None),
    ],
)
async def test_deprecated_prompt_picks_by_name(
    monkeypatch: pytest.MonkeyPatch, answers: list[Answer], optional: bool, expected: str | None
) -> None:
    """Saved keys are offered by name. Not a VCR test: no provider request runs; the claim is the local picker and key resolution."""
    api_keys.save_key(name='KEY', value='saved-secret')
    dialogs = script_command_dialogs(monkeypatch, answers)
    with pytest.warns(PydanticAIDeprecationWarning, match=DEPRECATED):
        result = await api_keys.prompt_api_key(prompt=Prompt(values=[]), label='Key', optional=optional)  # pyright: ignore[reportDeprecated]
    if isinstance(result, api_keys.KeyReference):
        assert result.name == 'KEY'
        result = api_keys.resolve_key(token=result)
    assert result == expected
    offered = [option.value for option in dialogs.asked[0].options]
    assert offered == ['KEY', 'enter', *(['none'] if optional else [])]


async def test_deprecated_optional_prompt_without_saved_keys_does_not_claim_to_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not a VCR test: no provider request runs; the claim is the local menu."""
    dialogs = script_command_dialogs(monkeypatch, [Pick(value='enter'), Type(text='manual')])
    with pytest.warns(PydanticAIDeprecationWarning, match=DEPRECATED):
        assert await api_keys.prompt_api_key(prompt=Prompt(values=[]), label='Key', optional=True) == 'manual'  # pyright: ignore[reportDeprecated]
    assert dialogs.asked[0].description == '/keys is empty.'
    assert not api_keys.load_keys()


@pytest.mark.parametrize('provider', ['openai-compatible', 'openrouter'])
@pytest.mark.parametrize('cancel', [False, True])
async def test_provider_saved_key(monkeypatch: pytest.MonkeyPatch, provider: str, cancel: bool) -> None:
    api_keys.save_key(name='MY_KEY', value='saved-secret')
    key_answer = Back() if cancel else Pick(value='MY_KEY')
    if provider == 'openai-compatible':
        script_command_dialogs(monkeypatch, [Type(text='http://localhost:8000'), key_answer])
        connection = await compatible.prompt_connection()
    else:
        script_command_dialogs(monkeypatch, [key_answer])
        method = iter(['down', 'enter'])
        monkeypatch.setattr(openrouter, 'menu_key', lambda: next(method))
        connection = await openrouter.prompt_connection(console=QUIET)
    if cancel:
        assert connection is None
    else:
        assert connection is not None
        assert connection.token == api_keys.KeyReference(name='MY_KEY')
        assert api_keys.resolve_key(token=connection.token) == 'saved-secret'


@pytest.mark.parametrize(
    ('provider', 'name'), [('openai-compatible', 'OPENAI_COMPATIBLE'), ('openrouter', 'OPENROUTER')]
)
async def test_provider_typed_key_is_saved_with_the_connection(
    monkeypatch: pytest.MonkeyPatch, provider: str, name: str
) -> None:
    """A typed key reaches /keys, under the connection name, only when the connection is saved.

    Not a VCR test: no provider request runs; the claim is local key storage.
    """
    if provider == 'openai-compatible':
        script_command_dialogs(
            monkeypatch, [Type(text='http://localhost:8000'), Pick(value='enter'), Type(text=' typed-secret ')]
        )
        server = await compatible.prompt_connection()
        assert server is not None
        assert api_keys.load_keys() == {}, 'nothing is saved before a model is chosen'
        save_token_connection(server, account=provider)
        saved = compatible.Connection.model_validate_json(load_credentials(account=provider) or '').token
    else:
        script_command_dialogs(monkeypatch, [Type(text=' typed-secret ')])
        method = iter(['down', 'enter'])
        monkeypatch.setattr(openrouter, 'menu_key', lambda: next(method))
        router = await openrouter.prompt_connection(console=QUIET)
        assert router is not None
        assert api_keys.load_keys() == {}, 'nothing is saved before a model is chosen'
        save_token_connection(router, account=provider)
        saved = openrouter.Connection.model_validate_json(load_credentials(account=provider) or '').token
    assert saved == api_keys.KeyReference(name=name)
    assert api_keys.load_keys()[name].get_secret_value() == 'typed-secret'


def test_a_typed_key_another_session_saved_meanwhile_is_not_overwritten() -> None:
    """Not a VCR test: no provider request runs; the claim is the local save race."""
    pending = TypedKey(name='OPENROUTER', value=SecretStr('mine'), replace=False)
    api_keys.save_key(name='OPENROUTER', value='theirs')
    with pytest.raises(UserError, match='Another session saved OPENROUTER in /keys meanwhile'):
        save_token_connection(openrouter.Connection(token=pending.value, pending_key=pending), account='openrouter')
    assert api_keys.load_keys()['OPENROUTER'].get_secret_value() == 'theirs'
    assert load_credentials(account='openrouter') is None


@pytest.mark.parametrize('provider', ['openai-compatible', 'anthropic-compatible'])
async def test_compatible_connection_offers_the_key_menu_without_saved_keys(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """Not a VCR test: no provider request runs; the claim is the local menu."""
    dialogs = script_command_dialogs(monkeypatch, [Type(text='http://localhost:8000'), Back()])
    assert await compatible.prompt_connection(provider) is None
    name = provider.upper().replace('-', '_')
    assert dialogs.asked[1] == Asked(
        kind='choose',
        title='Token (optional)',
        options=(Option(value='enter', label='Enter an API key'), Option(value='none', label='No API key')),
        description='\n'.join(
            wrap(f'/keys is empty. A key entered here is saved there for reuse, as {name}.', preview_width())
        ),
    )


@pytest.mark.parametrize(
    ('saved', 'answers'),
    [
        (True, [Pick(value='none')]),
        (False, [Pick(value='none')]),
        (False, [Pick(value='enter'), Type(text='')]),
    ],
)
async def test_compatible_connection_may_have_no_token(
    monkeypatch: pytest.MonkeyPatch, saved: bool, answers: list[Answer]
) -> None:
    """ "No API key" or an empty token builds a tokenless connection. Not a VCR test: no provider request runs; the claim is local connection construction."""
    if saved:
        api_keys.save_key(name='MY_KEY', value='saved-secret')
    dialogs = script_command_dialogs(monkeypatch, [Type(text='http://localhost:8000'), *answers])
    connection = await compatible.prompt_connection()
    assert connection is not None
    assert isinstance(connection.token, SecretStr) and not connection.token.get_secret_value()
    assert list(api_keys.load_keys()) == (['MY_KEY'] if saved else [])
    if len(answers) == 2:
        assert dialogs.asked[2].placeholder.endswith('or leave it empty for no key'), (
            'an empty token is allowed and says so'
        )

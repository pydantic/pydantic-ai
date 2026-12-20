"""One keyring read per session for every credential, older per-entry logins, and the no-keyring file fallback."""

import io
import os
import sqlite3
import stat
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID

import keyring
import keyring.backend
import keyring.core
import pytest
from cryptography.fernet import Fernet
from keyring.backends import SecretService
from keyring.errors import InitError, KeyringLocked, NoKeyringError, PasswordSetError
from rich.console import Console

from pydantic_ai.exceptions import UserError
from pydantic_ai.providers.openai_codex import OpenAICodexCredentials
from pydantic_ai_pax.auth import CodexAuth, CodexCredentials
from pydantic_ai_pax.config import credential_store
from pydantic_ai_pax.config.credential_store import (
    credentials_path,
    delete_credentials,
    has_credentials,
    load_credentials,
    save_credentials,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.conftest import stored_accounts

Vault = dict[tuple[str, str], str]
KEY = ('pydantic-ai-pax', 'encryption-key')
OLD_KEY = ('pydantic-clai2', 'encryption-key')
LEGACY = ('pydantic-clai2', 'openai-codex')
PLAINTEXT_WARNING = (
    'OS keyring is unavailable or has no saved entry; using 0600 plaintext credential files. '
    'Configure an OS keyring backend to encrypt credentials at rest.'
)


def fake_browser(url: str) -> bool:
    return True


def new_session() -> None:
    """Forget the key and fallback warning a previous process cached, as a restart would."""
    credential_store._stored_key.cache_clear()  # pyright: ignore[reportPrivateUsage]
    credential_store._PLAINTEXT_WARNED.clear()  # pyright: ignore[reportPrivateUsage]
    credential_store._ENCRYPTED_SKIPPED_WARNED.clear()  # pyright: ignore[reportPrivateUsage]
    credential_store._secret_service_lock = None  # pyright: ignore[reportPrivateUsage]


def legacy_chunks(vault: Vault, value: str, *, count: int = 3) -> None:
    """Store `value` the way an older Pax split large bundles for Windows' per-entry size limit."""
    generation = 'a' * 32
    vault[LEGACY] = f'clai-chunks-v1:{generation}:{count}'
    size = -(-len(value) // count)
    for index in range(count):
        vault[f'pydantic-clai2.openai-codex.{generation}.{index}', 'openai-codex'] = value[
            index * size : (index + 1) * size
        ]


@pytest.fixture
def fallback(tmp_path: Path) -> Path:
    return tmp_path / 'config' / 'credentials.json'


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch, vault: Vault) -> list[tuple[str, str]]:
    """Reads of entries that exist: on macOS, each one can ask the user for their password."""
    seen: list[tuple[str, str]] = []

    def get(service: str, account: str) -> str | None:
        if (value := vault.get((service, account))) is not None:
            seen.append((service, account))
        return value

    monkeypatch.setattr(keyring, 'get_password', get)
    return seen


def test_a_session_reads_one_keyring_entry(vault: Vault, reads: list[tuple[str, str]]) -> None:
    """Marcelo's startup read `api-keys` once per plugin plus each plugin's own entry: 4 prompts, not 1."""
    accounts = ('api-keys', 'linear', 'posthog', 'mcp-day_ai')
    for account in accounts:
        save_credentials(account=account, value=f'{account}-secret')
    assert list(vault) == [KEY]
    assert stored_accounts() == set(accounts)
    new_session()
    reads.clear()
    for _ in range(3):
        assert [load_credentials(account=account) for account in accounts] == [
            f'{account}-secret' for account in accounts
        ]
    save_credentials(account='linear', value='refreshed')
    assert load_credentials(account='linear') == 'refreshed'
    assert reads == [KEY]


@pytest.mark.parametrize('value', ['small', 'x' * 12000, '\U0001f511' * 2000])
def test_round_trip_is_encrypted_at_rest(vault: Vault, fallback: Path, value: str) -> None:
    assert load_credentials(fallback=fallback) is None
    save_credentials(fallback=fallback, value=value)
    encrypted = fallback.with_suffix('.enc')
    assert value.encode() not in encrypted.read_bytes()
    if sys.platform != 'win32':  # pragma: no branch
        assert stat.S_IMODE(encrypted.stat().st_mode) == 0o600
    assert not fallback.exists()
    assert list(vault) == [KEY]
    new_session()
    assert load_credentials(fallback=fallback) == value


async def test_large_codex_credentials(vault: Vault) -> None:
    source = CodexCredentials()
    credentials = OpenAICodexCredentials(
        access_token='fake-access' * 500, refresh_token='fake-refresh' * 300, account_id='fake-account'
    )
    await source.save_login(credentials)
    assert await source.load() == credentials
    refreshed = OpenAICodexCredentials(
        access_token='refreshed' * 500, refresh_token='new-refresh' * 300, account_id='fake-account'
    )
    await source.save(refreshed)
    assert await source.load() == refreshed
    assert list(vault) == [KEY]


def test_legacy_login_moves_into_an_encrypted_file(vault: Vault, reads: list[tuple[str, str]], fallback: Path) -> None:
    vault[LEGACY] = '{"access_token":"legacy"}'
    assert load_credentials(fallback=fallback) == '{"access_token":"legacy"}'
    assert reads.count(LEGACY) == 1, 'moving it reads the older entry once'
    assert list(vault) == [KEY]
    new_session()
    reads.clear()
    assert load_credentials(fallback=fallback) == '{"access_token":"legacy"}'
    assert reads == [KEY]


def test_legacy_chunked_login_moves_into_an_encrypted_file(vault: Vault, fallback: Path) -> None:
    legacy_chunks(vault, 'x' * 5000)
    assert load_credentials(fallback=fallback) == 'x' * 5000
    assert list(vault) == [KEY]
    assert load_credentials(fallback=fallback) == 'x' * 5000


def test_newer_login_wins_a_migration_race(vault: Vault, monkeypatch: pytest.MonkeyPatch, fallback: Path) -> None:
    """Another process saves a new login between this one reading the older entry and moving it."""
    vault[LEGACY] = 'older'
    original_get = keyring.get_password

    def get(service: str, account: str) -> str | None:
        """The first read is the older entry; the other process saves right after it."""
        value = original_get(service, account)
        monkeypatch.setattr(keyring, 'get_password', original_get)
        save_credentials(fallback=fallback, value='newer')
        return value

    monkeypatch.setattr(keyring, 'get_password', get)
    assert load_credentials(fallback=fallback) == 'newer'
    assert load_credentials(fallback=fallback) == 'newer'


def test_swept_staging_file_leaves_the_move_to_the_other_process(
    vault: Vault, monkeypatch: pytest.MonkeyPatch, fallback: Path
) -> None:
    """A concurrent migration's stale-file sweep removed this one's staging file before it was linked."""
    vault[LEGACY] = 'older'

    def swept(source: str, destination: Path) -> None:
        raise FileNotFoundError(source)

    monkeypatch.setattr('pydantic_ai_pax.config.private_files.os.link', swept)
    assert load_credentials(fallback=fallback) == 'older'
    assert vault[LEGACY] == 'older', 'the entry stays until a move succeeds'


def test_key_created_by_another_process_is_used(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two first-ever saves race; the one that waited on the lock reuses the key instead of replacing it."""
    other = 'c2VjcmV0LWtleS1mcm9tLWFub3RoZXItcHJvY2VzcyE='
    original_get = keyring.get_password

    def get(service: str, account: str) -> str | None:
        value = original_get(service, account)
        if (service, account) == KEY and value is None:
            vault[KEY] = other
        return value

    monkeypatch.setattr(keyring, 'get_password', get)
    save_credentials(value='mine')
    assert vault == {KEY: other}
    new_session()
    assert load_credentials() == 'mine'


@pytest.mark.parametrize('damage', ['lost key', 'malformed key', 'corrupt file'])
def test_undecryptable_login_asks_to_reconnect(vault: Vault, fallback: Path, damage: str) -> None:
    save_credentials(fallback=fallback, value='secret')
    new_session()
    if damage == 'lost key':
        del vault[KEY]
    elif damage == 'malformed key':
        vault[KEY] = 'not a Fernet key'
    else:
        fallback.with_suffix('.enc').write_text('not a token')
    with pytest.raises(UserError, match='cannot be decrypted'):
        load_credentials(fallback=fallback)
    save_credentials(fallback=fallback, value='reconnected')
    assert load_credentials(fallback=fallback) == 'reconnected'


@pytest.mark.parametrize('manifest', ['clai-chunks-v1:bad', 'clai-chunks-v1:' + 'a' * 32 + ':0'])
def test_corrupt_manifest_can_be_replaced(vault: Vault, fallback: Path, manifest: str) -> None:
    vault[LEGACY] = manifest
    with pytest.raises(UserError, match='invalid'):
        load_credentials(fallback=fallback)
    save_credentials(fallback=fallback, value='replacement')
    assert load_credentials(fallback=fallback) == 'replacement'
    assert list(vault) == [KEY]


def test_missing_chunk(vault: Vault, fallback: Path) -> None:
    legacy_chunks(vault, 'x' * 5000)
    del vault[f'pydantic-clai2.openai-codex.{"a" * 32}.1', 'openai-codex']
    with pytest.raises(UserError, match='incomplete'):
        load_credentials(fallback=fallback)


def test_a_key_saved_under_the_old_service_is_copied_and_kept(
    vault: Vault, reads: list[tuple[str, str]], fallback: Path
) -> None:
    """An older Pax shares the credential files through the folder link, so it still needs its key."""
    save_credentials(fallback=fallback, value='secret')
    vault[OLD_KEY] = vault.pop(KEY)
    new_session()
    reads.clear()
    assert load_credentials(fallback=fallback) == 'secret'
    assert vault == {KEY: vault[OLD_KEY], OLD_KEY: vault[OLD_KEY]}
    assert reads == [OLD_KEY]
    new_session()
    reads.clear()
    assert load_credentials(fallback=fallback) == 'secret'
    assert reads == [KEY], 'the next session reads only the new entry'


def test_the_new_key_wins_over_the_old_one(vault: Vault, reads: list[tuple[str, str]], fallback: Path) -> None:
    save_credentials(fallback=fallback, value='secret')
    vault[OLD_KEY] = Fernet.generate_key().decode()
    new_session()
    reads.clear()
    assert load_credentials(fallback=fallback) == 'secret'
    assert reads == [KEY]
    assert vault[KEY] != vault[OLD_KEY]


def test_without_any_key_a_new_one_is_saved_under_the_new_service(vault: Vault, fallback: Path) -> None:
    assert load_credentials(fallback=fallback) is None
    save_credentials(fallback=fallback, value='secret')
    assert list(vault) == [KEY]


@pytest.mark.parametrize('error', [KeyringLocked, PasswordSetError, RuntimeError])
def test_a_failed_copy_still_decrypts_and_is_tried_again(
    vault: Vault, fallback: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    save_credentials(fallback=fallback, value='secret')
    vault[OLD_KEY] = vault.pop(KEY)
    stored = keyring.set_password

    def fail_set(service: str, account: str, value: str) -> None:
        raise error('Unlock the keyring first')

    monkeypatch.setattr(keyring, 'set_password', fail_set)
    new_session()
    assert load_credentials(fallback=fallback) == 'secret'
    assert list(vault) == [OLD_KEY]
    monkeypatch.setattr(keyring, 'set_password', stored)
    new_session()
    assert load_credentials(fallback=fallback) == 'secret'
    assert vault[KEY] == vault[OLD_KEY]


def test_a_locked_old_entry_is_not_a_fallback(vault: Vault, fallback: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading the old service behaves like reading the new one: a locked keyring is not "no keyring"."""
    stored = keyring.get_password

    def get(service: str, account: str) -> str | None:
        if (service, account) == OLD_KEY:
            raise KeyringLocked('Unlock the keyring first')
        return stored(service, account)

    monkeypatch.setattr(keyring, 'get_password', get)
    with pytest.raises(KeyringLocked):
        save_credentials(fallback=fallback, value='secret')
    assert vault == {}
    assert not fallback.exists()


NO_BACKEND = 'No recommended backend was available'
NOT_RETAINED = 'The credential backend did not retain the key.'


def warning(error: type[Exception], message: str = NO_BACKEND) -> str:
    """The fallback warning, ending with the keyring error that caused it."""
    return f'{PLAINTEXT_WARNING} (`{error.__name__}`: {message})'


@pytest.fixture
def no_keyring(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> type[Exception]:
    """Behave like keyring's `fail` backend: every call raises before touching a store."""
    error: type[Exception] = getattr(request, 'param', NoKeyringError)

    def raise_error(*args: str) -> None:
        raise error(NO_BACKEND)

    monkeypatch.setattr(keyring, 'get_password', raise_error)
    monkeypatch.setattr(keyring, 'set_password', raise_error)
    monkeypatch.setattr(keyring, 'delete_password', raise_error)
    return error


def assert_plaintext_fallback_round_trip(
    fallback: Path, caplog: pytest.LogCaptureFixture, *, saved: str, read: str | None = None
) -> None:
    """`saved` is the warning when the first save falls back, `read` (by default the same) when a new session reads it."""
    read = saved if read is None else read
    with caplog.at_level('WARNING', logger=credential_store.__name__):
        assert load_credentials(fallback=fallback) is None
        assert caplog.records == []
        save_credentials(fallback=fallback, value='{"access_token":"first"}')
        assert caplog.messages == [saved]
        assert load_credentials(fallback=fallback) == '{"access_token":"first"}'
        assert caplog.messages == [saved]
        new_session()
        assert load_credentials(fallback=fallback) == '{"access_token":"first"}'
        assert caplog.messages == [saved, read]
        save_credentials(fallback=fallback, value='{"access_token":"refreshed"}')
        assert load_credentials(fallback=fallback) == '{"access_token":"refreshed"}'
    assert caplog.messages == [saved, read]
    assert list(fallback.parent.glob('credentials.*')) == [fallback]
    if sys.platform != 'win32':  # pragma: no branch
        assert stat.S_IMODE(fallback.stat().st_mode) == 0o600


@pytest.mark.parametrize('no_keyring', [NoKeyringError, InitError, RuntimeError], indirect=True)
def test_file_fallback_when_no_keyring(
    fallback: Path, no_keyring: type[Exception], caplog: pytest.LogCaptureFixture
) -> None:
    assert_plaintext_fallback_round_trip(fallback, caplog, saved=warning(no_keyring))


@pytest.mark.parametrize('error', [NoKeyringError, RuntimeError, PasswordSetError, None])
def test_file_fallback_when_set_password_has_no_keyring(
    vault: Vault,
    fallback: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: type[Exception] | None,
) -> None:
    def fail_set(service: str, account: str, value: str) -> None:
        if error is not None:
            raise error(NO_BACKEND)

    monkeypatch.setattr(keyring, 'set_password', fail_set)
    saved = warning(NoKeyringError, NOT_RETAINED) if error is None else warning(error)
    assert_plaintext_fallback_round_trip(fallback, caplog, saved=saved, read=PLAINTEXT_WARNING)
    fallback.unlink()
    new_session()
    vault[LEGACY] = '{"access_token":"migrated"}'
    with caplog.at_level('WARNING', logger=credential_store.__name__):
        assert load_credentials(fallback=fallback) == '{"access_token":"migrated"}'
    assert LEGACY not in vault
    assert list(fallback.parent.glob('credentials.*')) == [fallback]


def test_file_fallback_with_kwallet_like_backend(
    fallback: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """KWallet backends fall back to the 0600 file whether writes are discarded or the wallet fails to open."""

    class DBusKeyring(keyring.backend.KeyringBackend):
        def connected(self, service: str) -> bool:
            return True

        def get_password(self, service: str, username: str) -> str | None:
            if not self.connected(service):
                raise KeyringLocked('Failed to unlock the keyring!')
            return None

        def set_password(self, service: str, username: str, password: str) -> None:
            pass

        def delete_password(self, service: str, username: str) -> None:
            pass  # pragma: no cover

    monkeypatch.setattr(keyring, 'get_password', keyring.core.get_password)
    monkeypatch.setattr(keyring, 'set_password', keyring.core.set_password)
    monkeypatch.setattr(keyring, 'delete_password', keyring.core.delete_password)
    monkeypatch.setattr(keyring.core, '_keyring_backend', DBusKeyring())
    assert_plaintext_fallback_round_trip(
        fallback, caplog, saved=warning(NoKeyringError, NOT_RETAINED), read=PLAINTEXT_WARNING
    )

    fallback.unlink()
    caplog.clear()
    new_session()

    class UnopenableKWalletBackend(DBusKeyring):
        def connected(self, service: str) -> bool:
            return False

    monkeypatch.setattr(keyring.core, '_keyring_backend', UnopenableKWalletBackend())
    assert_plaintext_fallback_round_trip(
        fallback, caplog, saved=warning(KeyringLocked, 'Failed to unlock the keyring!')
    )

    class OtherLockedBackend(keyring.backend.KeyringBackend):
        def get_password(self, service: str, username: str) -> str | None:
            raise KeyringLocked('Failed to unlock the collection!')

        def set_password(self, service: str, username: str, password: str) -> None:
            pass  # pragma: no cover

        def delete_password(self, service: str, username: str) -> None:
            pass  # pragma: no cover

    class ChainedBackend(keyring.backend.KeyringBackend):
        def __init__(self, backends: list[keyring.backend.KeyringBackend]) -> None:
            self.backends = backends

        def get_password(self, service: str, username: str) -> str | None:
            for child in self.backends:  # pragma: no branch
                return child.get_password(service, username)
            return None  # pragma: no cover

        def set_password(self, service: str, username: str, password: str) -> None:
            pass  # pragma: no cover

        def delete_password(self, service: str, username: str) -> None:
            pass  # pragma: no cover

    new_session()
    monkeypatch.setattr(
        keyring.core, '_keyring_backend', ChainedBackend([OtherLockedBackend(), UnopenableKWalletBackend()])
    )
    with pytest.raises(KeyringLocked):
        save_credentials(fallback=fallback, value='{"access_token":"secret"}')


SECRET_SERVICE_LOCKED = warning(KeyringLocked, 'Failed to unlock the collection!')


def locked_secret_service(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """Keyring's own Secret Service backend over a default collection nothing can unlock, as on headless Linux.

    Returns the unlock attempts, one per prompt a desktop would show.
    """
    unlocks: list[None] = []

    class Collection:
        def is_locked(self) -> bool:
            return True

        def unlock(self) -> None:
            unlocks.append(None)  # No agent answers the unlock prompt.

    class SecretStorage:
        @staticmethod
        def dbus_init() -> None:
            return None

        @staticmethod
        def get_default_collection(bus: None) -> Collection:
            return Collection()

    monkeypatch.setattr(SecretService, 'secretstorage', SecretStorage, raising=False)
    monkeypatch.setattr(keyring, 'get_password', keyring.core.get_password)
    monkeypatch.setattr(keyring, 'set_password', keyring.core.set_password)
    monkeypatch.setattr(keyring.core, '_keyring_backend', SecretService.Keyring())
    return unlocks


def test_file_fallback_with_a_locked_secret_service(
    fallback: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    unlocks = locked_secret_service(monkeypatch)
    assert_plaintext_fallback_round_trip(fallback, caplog, saved=SECRET_SERVICE_LOCKED)
    assert len(unlocks) == 2, 'one unlock attempt per session'


def test_a_save_while_secret_service_is_locked_replaces_the_encrypted_copy(
    vault: Vault, fallback: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A refresh saved over SSH wins over the older encrypted login once the desktop session unlocks the keyring."""
    save_credentials(fallback=fallback, value='old')
    unlocked = keyring.get_password, keyring.set_password
    locked_secret_service(monkeypatch)
    new_session()
    with caplog.at_level('WARNING', logger=credential_store.__name__):
        assert load_credentials(fallback=fallback) is None
    assert caplog.messages == [
        'Saved logins are encrypted with a key in the OS keyring, which cannot be read; they read as signed out '
        'until it can. (`KeyringLocked`: Failed to unlock the collection!)'
    ]
    save_credentials(fallback=fallback, value='refreshed')
    assert list(fallback.parent.glob('credentials.*')) == [fallback]
    monkeypatch.setattr(keyring, 'get_password', unlocked[0])
    monkeypatch.setattr(keyring, 'set_password', unlocked[1])
    new_session()
    assert load_credentials(fallback=fallback) == 'refreshed'
    save_credentials(fallback=fallback, value='encrypted again')
    assert list(fallback.parent.glob('credentials.*')) == [fallback.with_suffix('.enc')]
    assert load_credentials(fallback=fallback) == 'encrypted again'


def test_planted_staging_symlink_is_not_followed(
    fallback: Path, no_keyring: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symlink at the exact staging path the write would use never receives tokens."""
    target = fallback.parent / 'stolen.txt'
    fallback.parent.mkdir()
    target.write_text('untouched')
    staging = fallback.with_name(f'credentials.json.{"0" * 32}.tmp')
    staging.symlink_to(target)
    monkeypatch.setattr('pydantic_ai_pax.config.private_files.uuid4', lambda: UUID(int=0))
    save_credentials(fallback=fallback, value='{"access_token":"secret"}')
    assert target.read_text() == 'untouched'
    assert not staging.is_symlink()
    assert fallback.read_text(encoding='utf-8') == '{"access_token":"secret"}'


def test_staging_race_is_refused(fallback: Path, no_keyring: type[Exception], monkeypatch: pytest.MonkeyPatch) -> None:
    """A file appearing between the stale sweep and the open is refused, not written through."""
    real_open = os.open

    def planting_open(path: str, flags: int, mode: int = 0o777) -> int:
        if flags & os.O_EXCL:  # pragma: no branch
            Path(path).write_text('{"access_token":"attacker"}', encoding='utf-8')
        return real_open(path, flags, mode)

    monkeypatch.setattr('pydantic_ai_pax.config.private_files.os.open', planting_open)
    with pytest.raises(FileExistsError):
        save_credentials(fallback=fallback, value='{"access_token":"secret"}')
    assert not fallback.exists()


def test_stale_staging_files_are_cleared(fallback: Path, no_keyring: type[Exception]) -> None:
    fallback.parent.mkdir()
    stale = fallback.with_name('credentials.json.deadbeef.tmp')
    stale.write_text('{"access_token":"leaked-after-a-crash"}')
    unrelated = fallback.parent / 'other.tmp'
    unrelated.write_text('mine')
    save_credentials(fallback=fallback, value='{"access_token":"fresh"}')
    assert not stale.exists()
    assert unrelated.read_text() == 'mine'


def test_locked_keyring_is_not_a_fallback(fallback: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def locked(*args: str) -> None:
        raise KeyringLocked('Unlock the keyring first')

    monkeypatch.setattr(keyring, 'get_password', locked)
    with pytest.raises(KeyringLocked):
        save_credentials(fallback=fallback, value='secret')
    assert not fallback.exists()
    with pytest.raises(KeyringLocked):
        load_credentials(fallback=fallback)


def save_while_locked(monkeypatch: pytest.MonkeyPatch, *, fallback: Path, value: str) -> None:
    """Save from another thread, a separate SQLite lock holder like another process, that gives up on a held lock at once."""
    connect = sqlite3.connect

    def connect_without_waiting(path: Path, *, timeout: float) -> sqlite3.Connection:
        return connect(path, timeout=0)

    monkeypatch.setattr(sqlite3, 'connect', connect_without_waiting)
    with ThreadPoolExecutor(max_workers=1) as pool:
        saving = pool.submit(save_credentials, fallback=fallback, value=value)
        with pytest.raises(UserError, match='Another Pax process'):
            saving.result(timeout=READINESS_WAIT_TIMEOUT)
    monkeypatch.setattr(sqlite3, 'connect', connect)


def test_mixed_mode_saves_of_one_login_keep_one_copy(
    vault: Vault, fallback: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unlocked session cannot save while a locked one does, so neither deletes the copy the other writes.

    Not a VCR test: the credential store is local keyring and file state; no provider request is made.
    """
    save_credentials(fallback=fallback, value='old')
    new_session()
    get, write = keyring.get_password, credential_store.write_private
    locked = threading.current_thread()

    def locked_get(service: str, account: str) -> str | None:
        if threading.current_thread() is locked:
            raise NoKeyringError(NO_BACKEND)
        return get(service, account)

    def write_then_race(*, path: Path, value: str, replace: bool = True) -> None:
        """Between the locked save's write and its delete, the unlocked session saves too."""
        write(path=path, value=value, replace=replace)
        if threading.current_thread() is locked:
            save_while_locked(monkeypatch, fallback=fallback, value='unlocked')

    monkeypatch.setattr(keyring, 'get_password', locked_get)
    monkeypatch.setattr(credential_store, 'write_private', write_then_race)
    save_credentials(fallback=fallback, value='locked')
    assert list(fallback.parent.glob('credentials.*')) == [fallback]
    monkeypatch.setattr(credential_store, 'write_private', write)
    monkeypatch.setattr(keyring, 'get_password', get)
    save_credentials(fallback=fallback, value='unlocked')
    assert list(fallback.parent.glob('credentials.*')) == [fallback.with_suffix('.enc')]
    assert load_credentials(fallback=fallback) == 'unlocked'


def test_a_plaintext_login_saved_during_a_migration_wins(
    vault: Vault, monkeypatch: pytest.MonkeyPatch, fallback: Path
) -> None:
    """A locked session saves a new login after this one read the older entry; the older entry is dropped, not moved.

    Not a VCR test: the credential store is local keyring and file state; no provider request is made.
    """
    vault[LEGACY] = 'older'
    get = keyring.get_password

    def read_then_save(service: str, account: str) -> str | None:
        value = get(service, account)
        monkeypatch.setattr(keyring, 'get_password', get)
        credential_store.write_private(path=fallback, value='newer')
        return value

    monkeypatch.setattr(keyring, 'get_password', read_then_save)
    assert load_credentials(fallback=fallback) == 'newer'
    assert LEGACY not in vault
    assert load_credentials(fallback=fallback) == 'newer'


def test_a_save_waits_for_a_migration(vault: Vault, monkeypatch: pytest.MonkeyPatch, fallback: Path) -> None:
    """Another session cannot save while this one moves the older entry into its file.

    Not a VCR test: the credential store is local keyring and file state; no provider request is made.
    """
    vault[LEGACY] = 'older'
    write = credential_store.write_private
    migrating = threading.current_thread()

    def write_then_race(*, path: Path, value: str, replace: bool = True) -> None:
        """Between the move's write and its deletes, another session saves a new login."""
        write(path=path, value=value, replace=replace)
        if threading.current_thread() is migrating:
            save_while_locked(monkeypatch, fallback=fallback, value='newer')

    monkeypatch.setattr(credential_store, 'write_private', write_then_race)
    assert load_credentials(fallback=fallback) == 'older'
    assert list(vault) == [KEY]
    assert list(fallback.parent.glob('credentials.*')) == [fallback.with_suffix('.enc')]


def test_keyring_save_removes_plaintext_copy(vault: Vault, fallback: Path) -> None:
    fallback.parent.mkdir()
    fallback.write_text('{"access_token":"from-file"}', encoding='utf-8')
    assert load_credentials(fallback=fallback) == '{"access_token":"from-file"}'
    save_credentials(fallback=fallback, value='{"access_token":"in-keyring"}')
    assert not fallback.exists()
    assert load_credentials(fallback=fallback) == '{"access_token":"in-keyring"}'


async def test_login_reports_plaintext_location(no_keyring: type[Exception], monkeypatch: pytest.MonkeyPatch) -> None:
    """The fallback path is derived from the account, so login can name the file it wrote."""
    credentials = OpenAICodexCredentials(access_token='a', refresh_token='r', account_id='x')

    async def exchange(self: object) -> OpenAICodexCredentials:
        return credentials

    monkeypatch.setattr('pydantic_ai.providers.openai_codex.OpenAICodexOAuthFlow.exchange_code_from_callback', exchange)
    monkeypatch.setattr('pydantic_ai_pax.auth.open_browser', fake_browser)
    auth = CodexAuth(Console(file=io.StringIO()))
    message = await auth.login([])
    path = credentials_path()
    assert 'plaintext' in message
    assert str(path) in message
    assert await auth.source.load() == credentials


def test_fallback_paths_are_per_account(
    tmp_path: Path, no_keyring: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One account's fallback file cannot overwrite another's, and XDG decides the directory."""
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    codex = credentials_path()
    vllm = credentials_path(account='vllm')
    assert codex.parent == vllm.parent == tmp_path / 'pydantic-ai-pax'
    assert codex.name != vllm.name
    save_credentials(value='codex-tokens', account='openai-codex')
    save_credentials(value='vllm-token', account='vllm')
    assert load_credentials(fallback=codex) == 'codex-tokens'
    assert load_credentials(account='vllm', fallback=vllm) == 'vllm-token'


@pytest.mark.parametrize('legacy', [None, 'small', 'x' * 5000])
def test_delete_removes_every_copy(vault: Vault, fallback: Path, legacy: str | None) -> None:
    save_credentials(fallback=fallback, value='current')
    if legacy == 'small':
        vault[LEGACY] = legacy
    elif legacy is not None:
        legacy_chunks(vault, legacy)
    fallback.write_text('stale', encoding='utf-8')
    delete_credentials(fallback=fallback)
    assert list(vault) == [KEY]
    assert list(fallback.parent.glob('credentials.*')) == []
    delete_credentials(fallback=fallback)
    assert load_credentials(fallback=fallback) is None


def test_delete_clears_a_corrupt_manifest(vault: Vault, fallback: Path) -> None:
    vault[LEGACY] = 'clai-chunks-v1:broken'
    delete_credentials(fallback=fallback)
    assert vault == {}


def test_delete_skips_chunks_that_are_already_gone(fallback: Path) -> None:
    keyring.set_password(*LEGACY, f'clai-chunks-v1:{"0" * 32}:2')
    delete_credentials(fallback=fallback)
    assert load_credentials(fallback=fallback) is None


def test_delete_without_keyring_removes_the_file(no_keyring: type[Exception], fallback: Path) -> None:
    save_credentials(fallback=fallback, value='plain')
    delete_credentials(fallback=fallback)
    assert not fallback.exists()


def test_an_older_per_entry_login_counts_as_signed_in_and_moves_into_its_file(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookups: list[str] = []
    stored = keyring.get_password

    def get(service: str, account: str) -> str | None:
        lookups.append(account)
        return stored(service, account)

    monkeypatch.setattr(keyring, 'get_password', get)
    vault[LEGACY] = '{"access_token":"legacy"}'
    assert has_credentials(account='openai-codex')
    assert list(vault) == [KEY] and credentials_path().with_suffix('.enc').is_file()
    lookups.clear()
    assert has_credentials(account='openai-codex'), 'the file answers now'
    assert not has_credentials(account='openai-codex@work'), 'profiles came after per-entry logins'
    assert not has_credentials(account='github-copilot')
    assert not has_credentials(account='github-copilot')
    assert lookups == ['github-copilot'], 'an account without an older entry is looked up once'


def test_a_locked_keyring_is_signed_out_until_it_unlocks(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    stored = keyring.get_password

    def locked(service: str, account: str) -> str | None:
        raise KeyringLocked('Unlock the keyring first')

    monkeypatch.setattr(keyring, 'get_password', locked)
    vault[LEGACY] = '{"access_token":"legacy"}'
    assert not has_credentials(account='openai-codex')
    monkeypatch.setattr(keyring, 'get_password', stored)
    assert has_credentials(account='openai-codex'), 'a failed lookup is tried again'

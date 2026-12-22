"""Credentials encrypted with one OS keyring key, with a private plaintext file when no usable keyring exists.

macOS asks before an app reads each keychain item, so one item per account (and per chunk of a large
bundle) meant one password prompt per credential at startup. The keyring now holds a single key, read at
most once per process; each account's secret is an encrypted file next to its lock file.
"""

import logging
import re
import sqlite3
import threading
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, suppress
from functools import cache
from pathlib import Path

import keyring
from cryptography.fernet import Fernet, InvalidToken
from keyring.errors import InitError, KeyringError, KeyringLocked, NoKeyringError, PasswordDeleteError, PasswordSetError

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config.private_files import file_lock, write_private as _write_private
from pydantic_ai_pax.paths import config_dir

_SERVICE = 'pydantic-ai-pax'
"""The keyring service that holds the encryption key."""
_LEGACY_SERVICE = 'pydantic-clai2'
"""The service before the rename: an older Pax keeps its key here, and saved each login as its own entry here before that."""
_ACCOUNT = 'openai-codex'
_KEY_ACCOUNT = 'encryption-key'
_PREFIX = 'clai-chunks-v1:'
_SLASH = '%2F'
"""How `/` is written in a credential file name; no account name Pax stores otherwise contains `%`."""
# A locked keyring is not "no keyring", except `kwallet.DBusKeyring`, which raises `KeyringLocked`
# whenever `connected()` returns `False` (`handle < 0`, e.g. when KWallet is disabled, unconfigured, or
# cannot open a wallet on KDE / Steam Deck), and a `SecretService` default collection that stays locked
# after asking to unlock it (headless Linux, SSH, or WSL, where no agent can unlock it). Neither can be
# told apart from a user-cancelled unlock.
# `SecretService` and `kwallet` also raise plain `RuntimeError` during backend priority/init when D-Bus or
# Secret Service is missing, and `kwallet.DBusKeyring.set_password` raises `PasswordSetError` when the
# wallet cannot be opened; `_get_password` and `_set_password` wrap keyring calls so `UserError` (a
# `RuntimeError` subclass raised by `_decrypt` and `_chunk_services`) is never caught as `_NO_KEYRING`.
_NO_KEYRING = (NoKeyringError, InitError, PasswordSetError)
_logger = logging.getLogger(__name__)


_secret_service_lock: KeyringLocked | None = None
"""The lock that left Secret Service unusable this process, so later reads do not ask to unlock it again."""


def _is_kwallet_locked(exc: KeyringLocked) -> bool:
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_qualname.endswith('DBusKeyring.get_password'):
            return True
        tb = tb.tb_next
    return False


def _is_secret_service_locked(exc: KeyringLocked) -> bool:
    tb = exc.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        if (
            frame.f_globals.get('__name__') == 'keyring.backends.SecretService'
            and frame.f_code.co_qualname == 'Keyring.get_preferred_collection'
        ):
            return True
        tb = tb.tb_next
    return False


def _get_password(*, service: str, account: str) -> str | None:
    global _secret_service_lock
    if (lock := _secret_service_lock) is not None:
        raise NoKeyringError(str(lock)) from lock
    try:
        return keyring.get_password(service, account)
    except KeyringLocked as exc:
        if _is_secret_service_locked(exc):
            _secret_service_lock = exc
            raise NoKeyringError(str(exc)) from exc
        if _is_kwallet_locked(exc):
            raise NoKeyringError(str(exc)) from exc
        raise
    except RuntimeError as exc:
        raise NoKeyringError(str(exc)) from exc


def _set_password(*, service: str, account: str, value: str) -> None:
    try:
        keyring.set_password(service, account, value)
    except RuntimeError as exc:
        raise NoKeyringError(str(exc)) from exc


_PLAINTEXT_WARNED = threading.Event()
_ENCRYPTED_SKIPPED_WARNED = threading.Event()


def _warn_once(warned: threading.Event, message: str, reason: Exception | None) -> None:
    """Log `message` once per process, ending with the keyring error behind it."""
    if warned.is_set():
        return
    warned.set()
    if reason is not None:
        error = reason.__cause__ or reason
        message += f' (`{type(error).__name__}`: {error})'
    _logger.warning(message)


def _warn_plaintext_fallback(reason: Exception | None = None) -> None:
    _warn_once(
        _PLAINTEXT_WARNED,
        'OS keyring is unavailable or has no saved entry; using 0600 plaintext credential files. '
        'Configure an OS keyring backend to encrypt credentials at rest.',
        reason,
    )


def credentials_path(*, account: str = _ACCOUNT) -> Path:
    """The private fallback file for one account, in the user's Pax config directory.

    Credentials are per user, like keyring entries, so `--database` does not move them.
    """
    root = config_dir()
    # A gateway profile such as `gateway/openai@work` stays one file in this folder, not a subfolder.
    return root / f'credentials-{account.replace("/", _SLASH)}.json'


_NO_OLDER_ENTRY: set[str] = set()
"""Default accounts already found to have no older per-entry login; this Pax never writes one."""


def has_credentials(*, account: str) -> bool:
    """Whether a login is saved for `account`.

    A file answers without decrypting anything or reading the keyring. A default account without one
    may still have a login an older Pax saved as its own keyring entry; that entry is moved into its
    file, as loading it would. Profiles came after per-entry logins, so they are never looked up, and a
    default account found without an entry is not looked up again this process, so turns read no entry.
    """
    encrypted, plaintext = _files(account=account, fallback=None)
    if encrypted.is_file() or plaintext.is_file():
        return True
    if '@' in account or account in _NO_OLDER_ENTRY:
        return False
    try:
        found = load_credentials(account=account) is not None
    except (KeyringError, UserError):
        return False  # A locked keyring or a lost key: look again next time.
    if not found:
        _NO_OLDER_ENTRY.add(account)
    return found


PLUGIN_KEY_PREFIX = 'plugin-key-'
"""Credential-store account prefix for third-party `KeySlot` references, isolated from logins and built-ins."""


def profile_accounts() -> list[str]:
    """Saved `PROVIDER@PROFILE` accounts, read from file names alone; nothing is decrypted."""
    return _accounts('*@*')


def plugin_key_accounts() -> list[str]:
    """Saved third-party `KeySlot` accounts, read from file names alone; nothing is decrypted."""
    return _accounts(f'{PLUGIN_KEY_PREFIX}*')


def _accounts(pattern: str) -> list[str]:
    paths = credentials_path(account='').parent.glob(f'credentials-{pattern}')
    names = {path.stem.removeprefix('credentials-') for path in paths if path.suffix in ('.enc', '.json')}
    return sorted(name.replace(_SLASH, '/') for name in names)


def storage_summary(*, account: str) -> str:
    """Where `account`'s credentials were just saved, as a sentence. Blocking."""
    # A keyring save removes the file, so its presence means the fallback was used.
    if (path := credentials_path(account=account)).exists():
        return f'No OS keyring is available; credentials are saved in plaintext at {path}.'
    return 'Credentials saved in the OS credential store.'


def write_private(*, path: Path, value: str, replace: bool = True) -> None:
    """Publish credential data privately, cleaning up abandoned staging files first."""
    for stale in path.parent.glob(f'{path.name}.*.tmp'):
        stale.unlink(missing_ok=True)
    _write_private(path, value, replace=replace)


_held = threading.local()
"""The accounts this thread holds the lock for, so a save inside a caller's lock does not wait on itself."""


@contextmanager
def credential_lock(*, account: str, busy: str) -> Generator[None]:
    """Serialize one account's read-modify-write across processes; the SQLite lock file holds no secrets.

    Reentrant per thread. `busy` is the error shown when the lock cannot be taken, so it can name what to close.
    """
    held: set[str] = _held.__dict__.setdefault('accounts', set())
    if account in held:
        yield
        return
    try:
        with file_lock(credentials_path(account=account).with_suffix('.lock')):
            held.add(account)
            try:
                yield
            finally:
                held.discard(account)
    except sqlite3.Error:
        raise UserError(busy) from None


def _account_lock(account: str) -> AbstractContextManager[None]:
    return credential_lock(account=account, busy=f'Another Pax process is updating the {account} login. Try again.')


@cache
def _stored_key() -> str | None:
    """The one keyring read a session needs. Cached, so the OS asks for permission at most once.

    A key that only an older Pax saved, under the service's old name, is copied to the new name. The old entry
    stays: an older Pax that is still installed shares the credential files through the folder link `pax_dir`
    leaves, and without the key it could not decrypt them, and reconnecting there would encrypt them with a new
    key this Pax cannot read.
    """
    if (key := _get_password(service=_SERVICE, account=_KEY_ACCOUNT)) is not None:
        return key
    if (key := _get_password(service=_LEGACY_SERVICE, account=_KEY_ACCOUNT)) is not None:
        with suppress(KeyringError):  # The copy is tried again next session; this one already has the key.
            _set_password(service=_SERVICE, account=_KEY_ACCOUNT, value=key)
    return key


def _cipher() -> Fernet | None:
    """`None` also for a malformed key: loads then ask to reconnect, and the next save replaces it."""
    if (key := _stored_key()) is None:
        return None
    try:
        return Fernet(key)
    except ValueError:
        return None


def _create_cipher() -> Fernet:
    if (cipher := _cipher()) is not None:
        return cipher
    with credential_lock(account=_KEY_ACCOUNT, busy='Cannot lock the credential key. Close other Pax sessions.'):
        _stored_key.cache_clear()  # Another process may have created it while this one waited.
        if (cipher := _cipher()) is not None:
            return cipher
        key = Fernet.generate_key().decode()
        _set_password(service=_SERVICE, account=_KEY_ACCOUNT, value=key)
        _stored_key.cache_clear()
        if _stored_key() != key:
            raise NoKeyringError('The credential backend did not retain the key.')
        return Fernet(key)


def _files(*, account: str, fallback: Path | None) -> tuple[Path, Path]:
    """The encrypted file used with a keyring, and the plaintext file used without one."""
    plaintext = fallback if fallback is not None else credentials_path(account=account)
    return plaintext.with_suffix('.enc'), plaintext


def _decrypt(path: Path) -> str:
    if (cipher := _cipher()) is not None:
        try:
            return cipher.decrypt(path.read_bytes()).decode()
        except InvalidToken:
            pass
    raise UserError(
        'Stored credentials cannot be decrypted: the keyring lost their key. Reconnect through /model add, '
        'or /keys for saved API keys; for Codex run /login openai-codex.'
    )


def load_credentials(*, account: str = _ACCOUNT, fallback: Path | None = None) -> str | None:
    """Read the encrypted file, a login saved per keyring entry by an older Pax, or the plaintext fallback."""
    encrypted, plaintext = _files(account=account, fallback=fallback)
    reason: Exception | None = None
    seen = _modified(plaintext)
    try:
        if encrypted.is_file():
            return _decrypt(encrypted)
        root = _get_password(service=_LEGACY_SERVICE, account=account)
    except _NO_KEYRING as exc:
        root, reason = None, exc
    if root is not None:
        return _migrate(root=root, account=account, encrypted=encrypted, plaintext=plaintext, seen=seen)
    if reason is not None and encrypted.is_file():
        _warn_once(
            _ENCRYPTED_SKIPPED_WARNED,
            'Saved logins are encrypted with a key in the OS keyring, which cannot be read; '
            'they read as signed out until it can.',
            reason,
        )
    if not plaintext.is_file():
        return None
    _warn_plaintext_fallback(reason)
    return plaintext.read_text(encoding='utf-8')


def save_credentials(*, value: str, account: str = _ACCOUNT, fallback: Path | None = None) -> None:
    """Encrypt to a file and drop any other copy; write the plaintext file only when no usable keyring exists.

    Holds the account's lock, so a save in another storage mode cannot delete the copy this one writes.
    """
    encrypted, plaintext = _files(account=account, fallback=fallback)
    with _account_lock(account):
        try:
            cipher = _create_cipher()
        except _NO_KEYRING as exc:
            _warn_plaintext_fallback(exc)
            write_private(path=plaintext, value=value)
            encrypted.unlink(missing_ok=True)  # Loads read it first once the keyring unlocks.
            return
        write_private(path=encrypted, value=cipher.encrypt(value.encode()).decode())
        _delete_keyring(account=account)
        plaintext.unlink(missing_ok=True)


def replace_credentials(*, value: str, account: str) -> bool:
    """Replace a saved login with refreshed tokens; `False`, writing nothing, once there is none.

    Holds the account's lock, which signing out holds while it deletes, so a refresh that finishes
    after a sign-out cannot sign the account back in: it either saves first and is then deleted, or
    finds nothing to replace.
    """
    with _account_lock(account):
        encrypted, plaintext = _files(account=account, fallback=None)
        if not (encrypted.is_file() or plaintext.is_file()):
            return False
        save_credentials(value=value, account=account)
        return True


def delete_credentials(*, account: str = _ACCOUNT, fallback: Path | None = None) -> None:
    """Forget a login everywhere it may be: encrypted file, older keyring entries, and the plaintext file."""
    encrypted, plaintext = _files(account=account, fallback=fallback)
    encrypted.unlink(missing_ok=True)
    try:
        _delete_keyring(account=account)
    except _NO_KEYRING:
        pass
    plaintext.unlink(missing_ok=True)


def _modified(path: Path) -> int | None:
    with suppress(FileNotFoundError):  # A concurrent save may remove it.
        return path.stat().st_mtime_ns
    return None


def _migrate(*, root: str, account: str, encrypted: Path, plaintext: Path, seen: int | None) -> str:
    """Move an older per-entry login into its encrypted file, so the next session reads no entry but the key.

    `seen` is the plaintext file's modification time when the entry was read: a login saved since then is newer.
    """
    value = _join_chunks(root=root, account=account)
    with _account_lock(account):
        if plaintext.is_file() and _modified(plaintext) != seen:
            _delete_entries(root=root, account=account)
            return plaintext.read_text(encoding='utf-8')
        try:
            cipher = _create_cipher()
        except _NO_KEYRING as exc:
            _warn_plaintext_fallback(exc)
            write_private(path=plaintext, value=value)
            _delete_entries(root=root, account=account)
            return value
        try:
            write_private(path=encrypted, value=cipher.encrypt(value.encode()).decode(), replace=False)
        except (FileExistsError, FileNotFoundError):
            # Another process saved or moved it first; its stale-file sweep may even have taken this staging file.
            return _decrypt(encrypted) if encrypted.is_file() else value
        _delete_entries(root=root, account=account)
        return value


def _chunk_services(*, value: str, account: str) -> list[str]:
    if not value.startswith(_PREFIX):
        return []
    match = re.fullmatch(r'clai-chunks-v1:([0-9a-f]{32}):([1-9][0-9]{0,3})', value)
    if match is None:
        raise UserError(
            'Stored credentials are invalid. Reconnect through /model add; for Codex run /login openai-codex.'
        )
    generation, count = match.groups()
    return [f'{_LEGACY_SERVICE}.{account}.{generation}.{index}' for index in range(int(count))]


def _join_chunks(*, root: str, account: str) -> str:
    """An older Pax's login: the root entry itself, or a bundle chunked for Windows' per-entry size limit."""
    services = _chunk_services(value=root, account=account)
    if not services:
        return root
    chunks: list[str] = []
    for service in services:
        chunk = _get_password(service=service, account=account)
        if chunk is None:
            raise UserError(
                'Stored credentials are incomplete. Reconnect through /model add; for Codex run /login openai-codex.'
            )
        chunks.append(chunk)
    return ''.join(chunks)


def _delete_keyring(*, account: str) -> None:
    if (root := _get_password(service=_LEGACY_SERVICE, account=account)) is not None:
        _delete_entries(root=root, account=account)


def _delete_entries(*, root: str, account: str) -> None:
    """Drop an older Pax's entry and its chunks, including a corrupt manifest's own entry."""
    try:
        services = _chunk_services(value=root, account=account)
    except UserError:
        services = []
    for service in [*services, _LEGACY_SERVICE]:
        try:
            keyring.delete_password(service, account)
        except PasswordDeleteError:
            pass  # A chunk may already be gone.

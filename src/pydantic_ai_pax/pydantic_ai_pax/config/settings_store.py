"""SQLite preferences with short transactions and explicit schema ownership."""

import hashlib
import os
import re
import sqlite3
from collections.abc import Callable, Collection, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import JsonValue, TypeAdapter, ValidationError

from pydantic_ai_pax.config import SETTING_FIELDS, STORED_MAIN_CHANNEL, PluginSettings, Settings, resolve_settings
from pydantic_ai_pax.config.input_bindings import InputBindings, canonical_key
from pydantic_ai_pax.config.model_references import (
    MODEL_REFERENCES,
    model_references,
    plugin_model_pins,
    renamed_members,
    renamed_references,
)
from pydantic_ai_pax.config.plugin_requirements import Requirements, merged_requirements
from pydantic_ai_pax.config.private_files import read_regular_file
from pydantic_ai_pax.models.profiles import ALL, DEFAULT, base_model, connection_candidates, parse_model, with_profile

# Re-exported: plugins imported them from here before `paths` existed.
from pydantic_ai_pax.paths import (
    config_dir as config_dir,
    state_dir as state_dir,
)

_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
_JSON_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
_CHAIN: TypeAdapter[list[str]] = TypeAdapter(list[str])
# Keep the original IDs on disk so older builds share the same preferences, without loading a second plugin.
_PLUGIN_NAMES = {
    'logfire': 'observability',
    'workspaces': 'worktrees',
    'sandbox': 'workspace',
    'cdp_browser': 'browser',
}
_STORED_PLUGIN_NAMES = {name: stored for stored, name in _PLUGIN_NAMES.items()}
_CURRENT_PACKAGE = re.compile(r'^pydantic_ai_pax(?=[.:]|$)')
"""Factories are stored under `pydantic_clai2`, which older builds import too; `PluginSettings` renames it on read."""
_LOGFIRE_FACTORY = re.compile(r'pydantic_(?:clai2|ai_pax)\.builtin_plugins\.logfire(?::\w+)?')
_LOGFIRE_SERVICE_NAME = 'logfire-service-name'
"""The `applied_migrations` row recording that a saved Logfire `service_name` left the old default."""
_PLAYWRIGHT_BROWSER_FACTORY = re.compile(r'pydantic_(?:clai2|ai_pax)\.builtin_plugins\.browser(?::\w+)?')
_EXTENDED_BINDINGS_KEY = 'input.bindings.v2'
"""Companion settings row for binding actions and keys added after v2.78/v2.79, which older builds ignore."""
MODEL_PREFERENCES = ('model', 'sessions.naming_model', 'run.decision_model')
"""Preferences naming a saved model or chain, which removing or renaming it would leave dangling."""
_LEGACY_BINDING_ACTIONS: tuple[Literal['send', 'steer', 'newline'], ...] = ('send', 'steer', 'newline')
_LEGACY_BINDING_DEFAULTS: dict[str, str] = {'send': 'enter', 'steer': 'alt-enter', 'newline': 'shift-enter'}
_LEGACY_BINDABLE_KEYS: frozenset[str] = frozenset(
    {
        'enter',
        'alt-enter',
        'shift-enter',
        'super-enter',
        'alt-shift-enter',
        'super-shift-enter',
        'ctrl-s',
        'alt-s',
        'alt-n',
        'f3',
    }
)


def _split_stored_bindings(bindings: InputBindings) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    """Split bindings into a v2.78/v2.79-compatible dict and extended overrides older builds ignore."""
    legacy: dict[str, JsonValue] = {
        action: key
        for action in _LEGACY_BINDING_ACTIONS
        if (key := canonical_key(bindings.key(action))) in _LEGACY_BINDABLE_KEYS
    }
    omitted_defaults = {_LEGACY_BINDING_DEFAULTS[a] for a in _LEGACY_BINDING_ACTIONS if a not in legacy}
    while colliding := [action for action, key in legacy.items() if key in omitted_defaults]:
        for action in colliding:
            del legacy[action]
            omitted_defaults.add(_LEGACY_BINDING_DEFAULTS[action])
    defaults = InputBindings()
    extended: dict[str, JsonValue] = {
        action: canonical_key(bindings.key(action)) for action in _LEGACY_BINDING_ACTIONS if action not in legacy
    }
    for action in ('question', 'queue'):
        if (key := canonical_key(bindings.key(action))) != defaults.key(action):
            extended[action] = key
    return legacy, extended


def canonical_plugin_id(plugin_id: str) -> str:
    """Use one runtime identity for old and current plugin names."""
    return _PLUGIN_NAMES.get(plugin_id, plugin_id)


def _is_retired_playwright_browser(factory: object) -> bool:
    return isinstance(factory, str) and _PLAYWRIGHT_BROWSER_FACTORY.fullmatch(factory) is not None


def canonical_plugin_declarations(plugins: Iterable[PluginSettings]) -> dict[str, PluginSettings]:
    """Keep declaration order, preferring an explicit current name over its old alias.

    When both `cdp_browser` and a retired Playwright `browser` declaration exist, `cdp_browser` wins: both
    built-ins existed side by side before `cdp_browser` became `browser`, and an older build can still write a
    Playwright `browser` row beside `cdp_browser`.
    """
    declarations = {plugin.id: plugin for plugin in plugins}
    if (
        'cdp_browser' in declarations
        and (browser := declarations.get('browser')) is not None
        and _is_retired_playwright_browser(browser.factory)
    ):
        del declarations['browser']
    renamed: dict[str, PluginSettings] = {}
    for plugin in declarations.values():
        current = canonical_plugin_id(plugin.id)
        if current != plugin.id and current in declarations:
            continue
        renamed[current] = plugin if current == plugin.id else plugin.model_copy(update={'id': current})
    return renamed


def _stored_plugin_id(plugin_id: str) -> str:
    """The ID a plugin's rows are stored under, so older builds that know the old name still find them."""
    current_id = canonical_plugin_id(plugin_id)
    return _STORED_PLUGIN_NAMES.get(current_id, current_id)


@dataclass(frozen=True, kw_only=True)
class StoredAccount:
    """An account as saved: no secrets, only what lists and orders it."""

    provider: str
    """The model prefix it runs, such as `openai-codex` or a plugin's `claude-code`."""
    profile: str | None
    """`None` for the provider's default account."""
    label: str | None = None
    """A name the user gave it; the profile is shown when there is none."""
    plugin_login: str | None = None
    """The plugin `/login` name that signed it in, such as `claude`; `None` when Pax keeps its credentials."""


def _approved_key(path: Path, scope: str | None) -> str:
    return str(path) if scope is None else f'{scope}\0{path}'


def file_sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes, as `approve_files` records it; `''` when it is not a regular file Pax can read."""
    try:
        return hashlib.sha256(read_regular_file(path)).hexdigest()
    except OSError:
        return ''


def setting_json(value: JsonValue) -> str:
    """A setting value as the JSON text the store keeps, so two values compare by their exact JSON."""
    return _JSON.dump_json(value).decode()


class SettingsStore:
    """Persist overrides, never credentials or conversation messages."""

    def __init__(self, path: Path | None = None, *, typed_paths: Iterable[Path] = ()) -> None:
        """Open or initialize a settings database at an explicit or user path.

        `typed_paths` are the other spellings of `path` a command can name, such as a symlinked folder as the user
        typed it: only `protected_paths` reads them.
        """
        self.path: Path = path or config_dir() / 'config.db'
        self.typed_paths: tuple[Path, ...] = tuple(typed_paths)
        if os.name == 'nt':
            self.path.parent.mkdir(parents=True, exist_ok=True)
        else:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if path is None:
                self.path.parent.chmod(0o700)
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except FileExistsError:
                if path is None:
                    self.path.chmod(0o600)
        with self._connect() as connection:
            version = connection.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0, 1):
                raise ValueError(f'Unsupported settings schema version: {version}')
            connection.execute('CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)')
            connection.execute('CREATE TABLE IF NOT EXISTS plugins (id TEXT PRIMARY KEY, declaration TEXT NOT NULL)')
            connection.execute(
                'CREATE TABLE IF NOT EXISTS model_settings (model TEXT PRIMARY KEY, settings_json TEXT NOT NULL)'
            )
            connection.execute('CREATE TABLE IF NOT EXISTS models (name TEXT PRIMARY KEY)')
            # Older builds ignore pending loads in this separate table, so user_version stays unchanged.
            connection.execute(
                'CREATE TABLE IF NOT EXISTS deferred_plugins (conversation TEXT, plugin TEXT, PRIMARY KEY (conversation, plugin))'
            )
            # Older builds never read cleanup preferences, so this table needs no schema version bump.
            connection.execute(
                'CREATE TABLE IF NOT EXISTS kept_worktrees (path TEXT PRIMARY KEY, checkout TEXT NOT NULL)'
            )
            # Requirement tags sit beside `plugins`, never inside a declaration: older builds validate
            # declarations strictly and never look at this table. It needs no schema version bump,
            # which those builds would refuse.
            connection.execute(
                'CREATE TABLE IF NOT EXISTS plugin_requirements (id TEXT PRIMARY KEY, requirements_json TEXT NOT NULL)'
            )
            # The contents `/plugins enable` approved for each project file, by absolute path, sit beside
            # `plugins` for the same reason: builds that do not check contents never read them.
            connection.execute(
                'CREATE TABLE IF NOT EXISTS approved_files (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL)'
            )
            # The project-file values `/project approve` approved, by the absolute folder holding `.pax` (or `.clai`) and
            # `/set` key, sit beside the rest for the same reason: builds that do not ask never read them.
            connection.execute(
                'CREATE TABLE IF NOT EXISTS approved_project_settings (root TEXT NOT NULL, key TEXT NOT NULL, '
                'value_json TEXT NOT NULL, PRIMARY KEY (root, key))'
            )
            # Fallback chains are their own table for the same reason: builds without chains never read it.
            connection.execute(
                'CREATE TABLE IF NOT EXISTS model_chains (name TEXT PRIMARY KEY, models_json TEXT NOT NULL)'
            )
            # Renamed-away model IDs, so a stale holder in another process fails closed instead of
            # falling back to the provider's default endpoint. Older builds never read this table.
            connection.execute('CREATE TABLE IF NOT EXISTS renamed_models (old TEXT PRIMARY KEY, new TEXT NOT NULL)')
            # Accounts hold no secrets: their order, label, and the plugin sign-in that owns them. The
            # default account's profile is ''.
            connection.execute(
                'CREATE TABLE IF NOT EXISTS accounts (provider TEXT NOT NULL, profile TEXT NOT NULL, label TEXT, '
                'plugin_login TEXT, position INTEGER NOT NULL, PRIMARY KEY (provider, profile))'
            )
            # Folder trust decisions, by the absolute folder they were made for, sit beside the rest for the
            # same reason. A repository's own files never reach this table: only `/trust` and the trust prompt write it.
            connection.execute(
                'CREATE TABLE IF NOT EXISTS workspace_trust (path TEXT PRIMARY KEY, trusted INTEGER NOT NULL)'
            )
            connection.execute('PRAGMA user_version = 1')
            # Data migrations are recorded here, not by raising `user_version`: `config.db` is shared with older
            # installs, which refuse to open any version but 0 and 1. Older builds never read this table.
            connection.execute('CREATE TABLE IF NOT EXISTS applied_migrations (name TEXT PRIMARY KEY)')
            connection.execute('BEGIN IMMEDIATE')
            if not connection.execute(
                'SELECT 1 FROM applied_migrations WHERE name = ?', (_LOGFIRE_SERVICE_NAME,)
            ).fetchone():
                _migrate_logfire_service_name(connection)
                connection.execute('INSERT INTO applied_migrations VALUES (?)', (_LOGFIRE_SERVICE_NAME,))

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.path, timeout=5)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def overrides(self) -> dict[str, JsonValue]:
        """Read recognized preferences without modifying unknown stored entries."""
        with self._connect() as connection:
            rows = {
                key: _JSON.validate_json(value)
                for key, value in connection.execute('SELECT key, value_json FROM settings')
                if key in SETTING_FIELDS or key == _EXTENDED_BINDINGS_KEY
            }
        extended = rows.pop(_EXTENDED_BINDINGS_KEY, None)
        # Main `input.bindings` is always written alongside `.v2`; missing means an older build reset it, and its keys win.
        if isinstance(extended, dict) and isinstance(base := rows.get('input.bindings'), dict):
            rows['input.bindings'] = {**extended, **base}
        return rows

    def load(self) -> Settings:
        """Resolve persisted overrides against built-in defaults."""
        return resolve_settings(self.overrides(), stored=True)

    def kept_worktree(self, path: Path) -> str | None:
        """The checkout identity whose exit cleanup was declined permanently, if saved."""
        with self._connect() as connection:
            row = connection.execute('SELECT checkout FROM kept_worktrees WHERE path = ?', (str(path),)).fetchone()
        return row[0] if row else None

    def keep_worktree(self, path: Path, *, checkout: str) -> None:
        """Suppress exit cleanup for this checkout, replacing any earlier checkout at the same path.

        Choices for checkouts that no longer exist are forgotten.
        """
        with self._connect() as connection:
            gone = [row for row in connection.execute('SELECT path FROM kept_worktrees') if not os.path.exists(row[0])]
            connection.executemany('DELETE FROM kept_worktrees WHERE path = ?', gone)
            connection.execute(
                'INSERT INTO kept_worktrees VALUES (?, ?) ON CONFLICT(path) DO UPDATE SET checkout = excluded.checkout',
                (str(path), checkout),
            )

    def worktree_remove_commands(self) -> dict[str, list[str]]:
        """Read only cleanup configuration on exit; `ValueError` if it is invalid or cannot be read."""
        try:
            with self._connect() as connection:
                row = connection.execute(
                    'SELECT value_json FROM settings WHERE key = ?', ('worktrees.remove_commands',)
                ).fetchone()
        except sqlite3.Error as exc:
            raise ValueError(str(exc)) from exc
        if row is None:
            return {}
        return resolve_settings({'worktrees.remove_commands': _JSON.validate_json(row[0])}).worktree_remove_commands

    def set(self, key: str, value: JsonValue) -> None:
        """Validate before committing a single override."""
        resolved = resolve_settings({key: value})
        # Older builds reject `main`, so it keeps the name they know; reading it back gives `main`.
        stored: JsonValue = STORED_MAIN_CHANNEL if key == 'updates.channel' and value == 'main' else value
        extended_bindings: dict[str, JsonValue] | None = None
        if key == 'input.bindings':
            stored, extended_bindings = _split_stored_bindings(resolved.input_bindings)
        with self._connect() as connection:
            connection.execute(
                'INSERT INTO settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json',
                (key, _JSON.dump_json(stored).decode()),
            )
            if key == 'input.bindings':
                if extended_bindings:
                    connection.execute(
                        'INSERT INTO settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json',
                        (_EXTENDED_BINDINGS_KEY, _JSON.dump_json(extended_bindings).decode()),
                    )
                else:
                    connection.execute('DELETE FROM settings WHERE key = ?', (_EXTENDED_BINDINGS_KEY,))

            if key == 'model' and isinstance(value, str):
                connection.execute('INSERT OR IGNORE INTO models VALUES (?)', (value,))
                connection.execute('DELETE FROM renamed_models WHERE old = ?', (value,))

    def models(self) -> list[str]:
        """Models explicitly saved for reuse, in name order."""
        with self._connect() as connection:
            return [row[0] for row in connection.execute('SELECT name FROM models ORDER BY name')]

    def add_model(self, *, name: str, settings: dict[str, JsonValue] | None = None) -> None:
        """Remember a model without selecting it; initial `settings` require an unused identity."""
        with self._connect() as connection:
            if settings is not None:
                connection.execute('BEGIN IMMEDIATE')
                if _name_taken(connection, name):
                    raise ValueError(f'{name} already has a saved entry or settings. Nothing was changed.')
                if settings:
                    connection.execute('INSERT INTO model_settings VALUES (?, ?)', (name, setting_json(settings)))
            connection.execute('INSERT OR IGNORE INTO models VALUES (?)', (name,))
            connection.execute('DELETE FROM renamed_models WHERE old = ?', (name,))

    def duplicate_model(self, *, source: str, name: str, live_models: Iterable[str] = ()) -> None:
        """Copy `source`'s saved settings to `name`, carrying inherited connection bindings like a rename."""
        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            if _name_taken(connection, name):
                raise ValueError(f'{name} already has a saved entry or settings. Nothing was changed.')
            settings = _carried_model_settings(connection, old=source, new=name, verb='duplicate')
            dependents = _model_connections(connection, old=source, new=name, live_models=live_models)
            connection.execute('INSERT OR IGNORE INTO models VALUES (?)', (name,))
            if settings:
                connection.execute('INSERT INTO model_settings VALUES (?, ?)', (name, setting_json(settings)))
            connection.execute('DELETE FROM renamed_models WHERE old = ?', (name,))
            for model, before in dependents.items():
                if _model_connection_settings(connection, model, _stored_model_settings(connection, model)) != before:
                    raise ValueError(
                        f'Cannot duplicate {source}: dependent model {model!r} would use different connection '
                        'settings. Set explicit endpoint and API-key references for it first. Nothing was changed.'
                    )

    def ensure_model(self, name: str) -> None:
        """Insert a bare `models` entry for startup sync, leaving a rename record for `name` intact."""
        with self._connect() as connection:
            renamed = connection.execute('SELECT 1 FROM renamed_models WHERE old = ?', (name,)).fetchone()
            if renamed and not (
                connection.execute('SELECT 1 FROM models WHERE name = ?', (name,)).fetchone()
                or connection.execute('SELECT 1 FROM model_settings WHERE model = ?', (name,)).fetchone()
            ):
                return
            connection.execute('INSERT OR IGNORE INTO models VALUES (?)', (name,))

    def renamed_to(self, name: str) -> str | None:
        """The ID `name` was renamed to, if a rename moved it away and it has not been reused since."""
        with self._connect() as connection:
            row = connection.execute('SELECT new FROM renamed_models WHERE old = ?', (name,)).fetchone()
            return row[0] if row else None

    def remove_model(self, *, name: str) -> bool:
        """Forget a model and its overrides; return `False` if a saved `model`, naming or decision model names it."""
        with self._connect() as connection:
            return self._remove_model(connection, name)

    @staticmethod
    def _remove_model(connection: sqlite3.Connection, name: str) -> bool:
        # Keep the default check and the deletes atomic across Pax sessions.
        connection.execute('BEGIN IMMEDIATE')
        if _model_in_use(connection, name):
            return False
        connection.execute('DELETE FROM models WHERE name = ?', (name,))
        connection.execute('DELETE FROM model_settings WHERE model = ?', (name,))
        if name.startswith('chain:'):
            # Removing a chain from `/model` removes the chain itself, so nothing can still run it.
            connection.execute('DELETE FROM model_chains WHERE name = ?', (name.removeprefix('chain:'),))
        return True

    def rename_model(
        self,
        *,
        old: str,
        new: str,
        live_models: Iterable[str] = (),
        project_plugin_pins: Iterable[tuple[str, str]] = (),
        before_commit: Callable[[], None] = lambda: None,
    ) -> None:
        """Move a saved model and all overrides atomically, updating saved model references.

        An occupied destination, including settings for an unlisted model, is never overwritten.
        """
        if old == new:
            return
        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            if _name_taken(connection, new):
                raise ValueError(f'{new} already has a saved entry or settings. Nothing was changed.')
            _check_model_plugin_pins(connection, model=old, project_pins=project_plugin_pins)
            settings = _carried_model_settings(connection, old=old, new=new)
            loses_connection = bool(
                _model_connection_settings(connection, old, _stored_model_settings(connection, old))
            )
            dependents = _model_connections(connection, old=old, new=new, live_models=live_models)
            connection.execute('INSERT OR IGNORE INTO models VALUES (?)', (new,))
            connection.execute('DELETE FROM models WHERE name = ?', (old,))
            connection.execute('DELETE FROM model_settings WHERE model = ?', (old,))
            if settings:
                connection.execute('INSERT INTO model_settings VALUES (?, ?)', (new, setting_json(settings)))
            _rename_stored_model_references(connection, old=old, new=new)
            connection.execute('UPDATE renamed_models SET new = ? WHERE new = ?', (new, old))
            if loses_connection:
                connection.execute(
                    'INSERT INTO renamed_models VALUES (?, ?) ON CONFLICT(old) DO UPDATE SET new = excluded.new',
                    (old, new),
                )
            connection.execute('DELETE FROM renamed_models WHERE old = ?', (new,))
            for model, before in dependents.items():
                if _model_connection_settings(connection, model, _stored_model_settings(connection, model)) != before:
                    raise ValueError(
                        f'Cannot change {old}: dependent model {model!r} would use different connection settings. '
                        'Set explicit endpoint and API-key references for it first. Nothing was changed.'
                    )
            before_commit()

    def chains(self) -> dict[str, list[str]]:
        """Saved fallback chains by name, each its models in order; an unreadable row is skipped, not changed."""
        chains: dict[str, list[str]] = {}
        with self._connect() as connection:
            for name, models in connection.execute('SELECT name, models_json FROM model_chains ORDER BY name'):
                try:
                    chains[name] = _CHAIN.validate_json(models)
                except ValidationError:
                    continue
        return chains

    def save_chain(self, *, name: str, models: list[str]) -> None:
        """Save a chain and offer it as `chain:NAME` in the model list."""
        with self._connect() as connection:
            connection.execute(
                'INSERT INTO model_chains VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET models_json = excluded.models_json',
                (name, _CHAIN.dump_json(models).decode()),
            )
            connection.execute('INSERT OR IGNORE INTO models VALUES (?)', (f'chain:{name}',))

    def rename_chain(self, *, old: str, new: str) -> bool:
        """Rename a chain with its `/model` entry and settings; return `False` if a saved model preference names it.

        Raises `ValueError` if another session took `new` since the name was checked.
        """
        with self._connect() as connection:
            # Keep the checks and the renames atomic across Pax sessions, as removal does.
            connection.execute('BEGIN IMMEDIATE')
            if _model_in_use(connection, f'chain:{old}'):
                return False
            taken = 'SELECT 1 FROM model_chains WHERE name = ? UNION SELECT 1 FROM models WHERE name = ?'
            if connection.execute(taken, (new, f'chain:{new}')).fetchone() is not None:
                raise ValueError(f'chain:{new} already exists.')
            connection.execute('UPDATE model_chains SET name = ? WHERE name = ?', (new, old))
            connection.execute('UPDATE models SET name = ? WHERE name = ?', (f'chain:{new}', f'chain:{old}'))
            connection.execute('UPDATE model_settings SET model = ? WHERE model = ?', (f'chain:{new}', f'chain:{old}'))
            return True

    def accounts(self) -> list[StoredAccount]:
        """Saved accounts, grouped by provider in the order the user chose."""
        with self._connect() as connection:
            rows = connection.execute(
                'SELECT provider, profile, label, plugin_login FROM accounts ORDER BY provider, position, profile'
            ).fetchall()
        return [
            StoredAccount(provider=provider, profile=profile or None, label=label, plugin_login=plugin_login)
            for provider, profile, label, plugin_login in rows
        ]

    def add_account(self, account: StoredAccount) -> None:
        """Remember an account last in its provider's order; a known one keeps its place and label."""
        with self._connect() as connection:
            connection.execute(
                'INSERT INTO accounts SELECT ?, ?, ?, ?, '
                'COALESCE((SELECT MAX(position) + 1 FROM accounts WHERE provider = ?), 0) '
                'WHERE true ON CONFLICT(provider, profile) DO UPDATE SET plugin_login = excluded.plugin_login',
                (account.provider, account.profile or '', account.label, account.plugin_login, account.provider),
            )

    def rename_account(self, *, provider: str, profile: str | None, label: str | None) -> None:
        """Change the name an account is shown with; `None` shows its profile again."""
        with self._connect() as connection:
            connection.execute(
                'UPDATE accounts SET label = ? WHERE provider = ? AND profile = ?', (label, provider, profile or '')
            )

    def remove_account(self, *, provider: str, profile: str | None) -> None:
        """Forget an account; its credentials are the caller's to delete."""
        with self._connect() as connection:
            connection.execute('DELETE FROM accounts WHERE provider = ? AND profile = ?', (provider, profile or ''))

    def move_account(
        self, *, provider: str, profile: str | None, offset: int, fixed: Collection[str | None] = ()
    ) -> None:
        """Move an account `offset` places within its provider, clamped to the ends; `fixed` profiles keep their places."""
        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            order = [
                row[0]
                for row in connection.execute(
                    'SELECT profile FROM accounts WHERE provider = ? ORDER BY position, profile', (provider,)
                )
            ]
            pinned = {name or '' for name in fixed}
            movable = [name for name in order if name not in pinned]
            if (profile or '') not in movable:
                return
            index = movable.index(profile or '')
            movable.insert(max(0, min(len(movable) - 1, index + offset)), movable.pop(index))
            moved = iter(movable)
            order = [name if name in pinned else next(moved) for name in order]
            connection.executemany(
                'UPDATE accounts SET position = ? WHERE provider = ? AND profile = ?',
                [(position, provider, name) for position, name in enumerate(order)],
            )

    def reset(self, key: str) -> None:
        """Remove a setting override, restoring its default."""
        if key not in SETTING_FIELDS:
            raise ValueError(f'Unknown setting: {key}')
        with self._connect() as connection:
            connection.execute('DELETE FROM settings WHERE key = ?', (key,))
            if key == 'input.bindings':
                connection.execute('DELETE FROM settings WHERE key = ?', (_EXTENDED_BINDINGS_KEY,))

    def defer_plugin(self, conversation: str, plugin: str) -> None:
        """Remember a mid-conversation load even before the next request records it."""
        with self._connect() as connection:
            connection.execute('INSERT OR IGNORE INTO deferred_plugins VALUES (?, ?)', (conversation, plugin))

    def clear_deferred_plugins(self, conversation: str) -> None:
        """Forget plugin modes when a conversation is deleted or its ID reused."""
        with self._connect() as connection:
            connection.execute('DELETE FROM deferred_plugins WHERE conversation = ?', (conversation,))

    def deferred_plugins(self, conversation: str) -> frozenset[str]:
        """Plugins loaded after this conversation began."""
        with self._connect() as connection:
            rows = connection.execute('SELECT plugin FROM deferred_plugins WHERE conversation = ?', (conversation,))
            return frozenset(row[0] for row in rows)

    def plugins(self) -> list[PluginSettings]:
        """Return declarations in stable identifier order without importing code."""
        with self._connect() as connection:
            plugins = [
                PluginSettings.model_validate_json(row[0])
                for row in connection.execute('SELECT declaration FROM plugins ORDER BY id')
            ]
        return sorted(canonical_plugin_declarations(plugins).values(), key=lambda plugin: plugin.id)

    def plugin_requirements(self, plugin_id: str) -> JsonValue | None:
        """The stored requirement tags for a plugin's settings, as saved; `None` when it has none.

        Text that is not JSON comes back as a string, which `stored_requirements` treats as unreadable.
        """
        with self._connect() as connection:
            return self._requirements_row(connection, _declared_plugin_id(connection, plugin_id))

    def save_plugin(
        self, plugin: PluginSettings, *, requires: Requirements | None = None, overwrite: bool = True
    ) -> None:
        """Persist an explicitly trusted plugin declaration with the writer's requirement tags.

        `requires` is what the plugin declares for its settings. Stored tags on values left unchanged
        are kept, so saving never strips a tag another build attached. Both rows change in one transaction.
        `overwrite=False` atomically rejects an existing declaration, including a legacy ID alias.
        """
        current_id = canonical_plugin_id(plugin.id)
        stored_factory = _CURRENT_PACKAGE.sub('pydantic_clai2', plugin.factory)
        plugin = plugin.model_copy(update={'id': _stored_plugin_id(current_id), 'factory': stored_factory})
        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            declared_id = _declared_plugin_id(connection, current_id)
            old = connection.execute('SELECT declaration FROM plugins WHERE id = ?', (declared_id,)).fetchone()
            if old is not None and not overwrite:
                raise ValueError(f'Plugin {current_id} already exists; it has not been changed.')
            if not plugin.enabled:
                connection.execute('DELETE FROM deferred_plugins WHERE plugin = ?', (current_id,))
            saved = _saved_declaration(old[0]) if old is not None else {}
            # Tags without a declaration were left by a build that deleted it without knowing this table,
            # and tags on another factory's declaration describe that plugin, not this one.
            same_plugin = old is not None and saved.get('factory') == plugin.factory
            old_row = self._requirements_row(connection, declared_id) if same_plugin else None
            settings = saved.get('settings')
            row = merged_requirements(
                old_settings=settings if same_plugin and isinstance(settings, dict) else {},
                old_row=old_row,
                new_settings=plugin.settings,
                declared=requires or {},
            )
            if current_id != plugin.id:
                connection.execute('DELETE FROM plugins WHERE id = ?', (current_id,))
                connection.execute('DELETE FROM plugin_requirements WHERE id = ?', (current_id,))
            connection.execute(
                'INSERT INTO plugins VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET declaration = excluded.declaration',
                (plugin.id, plugin.model_dump_json()),
            )
            self._save_plugin_requirements(connection, plugin.id, row)

    def update_plugin_requirements(self, plugin: PluginSettings, *, requires: Requirements) -> None:
        """Attach learned tags to the current declaration without restoring a removed or replaced plugin.

        The existence and identity checks and the write are one immediate transaction, so a store that removes or
        replaces the plugin between them cannot win.
        """
        with self._connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            plugin_id = _declared_plugin_id(connection, plugin.id)
            row = connection.execute('SELECT declaration FROM plugins WHERE id = ?', (plugin_id,)).fetchone()
            if row is None:
                return
            current = PluginSettings.model_validate_json(row[0])
            if (current.factory, current.path) != (plugin.factory, plugin.path):
                return
            requirements = merged_requirements(
                old_settings=current.settings,
                old_row=self._requirements_row(connection, plugin_id),
                new_settings=current.settings,
                declared=requires,
            )
            self._save_plugin_requirements(connection, plugin_id, requirements)

    @staticmethod
    def _save_plugin_requirements(
        connection: sqlite3.Connection, plugin_id: str, requirements: dict[str, JsonValue]
    ) -> None:
        if requirements:
            connection.execute(
                'INSERT INTO plugin_requirements VALUES (?, ?) '
                'ON CONFLICT(id) DO UPDATE SET requirements_json = excluded.requirements_json',
                (plugin_id, _JSON_OBJECT.dump_json(requirements).decode()),
            )
        else:
            connection.execute('DELETE FROM plugin_requirements WHERE id = ?', (plugin_id,))

    @staticmethod
    def _requirements_row(connection: sqlite3.Connection, plugin_id: str) -> JsonValue | None:
        row = connection.execute(
            'SELECT requirements_json FROM plugin_requirements WHERE id = ?', (plugin_id,)
        ).fetchone()
        if row is None:
            return None
        try:
            value = _JSON.validate_json(row[0])
        except ValidationError:
            return row[0]
        # A stored JSON `null` is not "no tags": hand back the text, which readers treat as unreadable.
        return row[0] if value is None else value

    def delete_plugin(self, plugin_id: str) -> None:
        """Forget a declaration and its requirement tags; a plugin file in the plugins folder is not deleted."""
        current_id = canonical_plugin_id(plugin_id)
        stored_id = _stored_plugin_id(current_id)
        with self._connect() as connection:
            connection.execute('DELETE FROM deferred_plugins WHERE plugin = ?', (current_id,))
            connection.execute('DELETE FROM plugins WHERE id IN (?, ?)', (current_id, stored_id))
            connection.execute('DELETE FROM plugin_requirements WHERE id IN (?, ?)', (current_id, stored_id))

    def approved_sha256(self, path: Path, scope: str | None = None) -> str | None:
        """The SHA-256 of the file at `path` as `/plugins enable` last approved it for `scope`, or `None` if it never did.

        A `scope` falls back to the file's unscoped approval, which hook files had before they got their own scope.
        """
        keys = (_approved_key(path, scope), str(path))
        with self._connect() as connection:
            rows = dict(connection.execute('SELECT path, sha256 FROM approved_files WHERE path IN (?, ?)', keys))
        return next((rows[key] for key in keys if key in rows), None)

    def approve_files(self, digests: Mapping[Path, str], scope: str | None = None) -> None:
        """Remember each file's SHA-256 as approved now, by its absolute path and `scope`.

        A `scope`, such as the hooks plugin's, keeps its approvals apart: they never approve a plugin's own file.
        """
        with self._connect() as connection:
            connection.executemany(
                'INSERT INTO approved_files VALUES (?, ?) ON CONFLICT(path) DO UPDATE SET sha256 = excluded.sha256',
                [(_approved_key(path, scope), digest) for path, digest in digests.items()],
            )

    def approved_project_settings(self, root: Path) -> dict[str, str]:
        """The project-file values `/project approve` approved for `root`, as `setting_json` text by `/set` key."""
        with self._connect() as connection:
            rows = connection.execute(
                'SELECT key, value_json FROM approved_project_settings WHERE root = ? ORDER BY key',
                (str(root.resolve()),),
            ).fetchall()
        return dict(rows)

    def approve_project_settings(self, root: Path, values: Mapping[str, JsonValue]) -> None:
        """Approve each project-file value for `root`, replacing a value approved before."""
        with self._connect() as connection:
            connection.executemany(
                'INSERT INTO approved_project_settings VALUES (?, ?, ?) '
                'ON CONFLICT(root, key) DO UPDATE SET value_json = excluded.value_json',
                [(str(root.resolve()), key, setting_json(value)) for key, value in values.items()],
            )

    def revoke_project_settings(self, root: Path, keys: Iterable[str]) -> None:
        """Forget the approvals of `keys` for `root`."""
        with self._connect() as connection:
            connection.executemany(
                'DELETE FROM approved_project_settings WHERE root = ? AND key = ?',
                [(str(root.resolve()), key) for key in keys],
            )

    def workspace_trust(self, path: Path) -> bool | None:
        """Whether you trusted the folder at `path`, by its absolute path; `None` when you never decided."""
        with self._connect() as connection:
            row = connection.execute('SELECT trusted FROM workspace_trust WHERE path = ?', (str(path),)).fetchone()
        return None if row is None else bool(row[0])

    def set_workspace_trust(self, path: Path, *, trusted: bool) -> None:
        """Remember whether you trust the folder at `path`, by its absolute path, replacing an earlier decision."""
        with self._connect() as connection:
            connection.execute(
                'INSERT INTO workspace_trust VALUES (?, ?) ON CONFLICT(path) DO UPDATE SET trusted = excluded.trusted',
                (str(path), int(trusted)),
            )

    def model_settings(self, model: str) -> dict[str, JsonValue]:
        """Saved overrides for one model; empty when none."""
        with self._connect() as connection:
            row = connection.execute('SELECT settings_json FROM model_settings WHERE model = ?', (model,)).fetchone()
        return _JSON_OBJECT.validate_json(row[0]) if row else {}

    def all_model_settings(self) -> dict[str, dict[str, JsonValue]]:
        """Saved overrides for every model that has any."""
        with self._connect() as connection:
            rows = connection.execute('SELECT model, settings_json FROM model_settings ORDER BY model').fetchall()
        return {model: _JSON_OBJECT.validate_json(settings) for model, settings in rows}

    def save_model_settings(self, model: str, settings: dict[str, JsonValue]) -> None:
        """Replace one model's overrides; an empty dict removes the row."""
        with self._connect() as connection:
            if not settings:
                connection.execute('DELETE FROM model_settings WHERE model = ?', (model,))
                return
            connection.execute(
                'INSERT INTO model_settings VALUES (?, ?) '
                'ON CONFLICT(model) DO UPDATE SET settings_json = excluded.settings_json',
                (model, _JSON_OBJECT.dump_json(settings).decode()),
            )
            connection.execute('DELETE FROM renamed_models WHERE old = ?', (model,))

    @property
    def plugins_dir(self) -> Path:
        """Folder scanned for drop-in plugins, next to the settings database."""
        return self.path.parent / 'plugins'


def _declared_plugin_id(connection: sqlite3.Connection, plugin_id: str) -> str:
    """The row `plugins()` reads for a plugin: its current ID over the legacy alias new rows are stored under.

    Matches `canonical_plugin_declarations`: when both `cdp_browser` and a retired Playwright `browser` row exist,
    `cdp_browser` is the active row.
    """
    current_id = canonical_plugin_id(plugin_id)
    stored_id = _stored_plugin_id(current_id)
    row = connection.execute('SELECT declaration FROM plugins WHERE id = ?', (current_id,)).fetchone()
    if row is None:
        return stored_id
    if (
        current_id == 'browser'
        and _is_retired_playwright_browser(_saved_declaration(row[0]).get('factory'))
        and connection.execute('SELECT 1 FROM plugins WHERE id = ?', (stored_id,)).fetchone() is not None
    ):
        return stored_id
    return current_id


def _model_in_use(connection: sqlite3.Connection, name: str) -> bool:
    """Whether a saved model preference names `name`."""
    placeholders = ', '.join('?' * len(MODEL_PREFERENCES))
    rows = connection.execute(f'SELECT value_json FROM settings WHERE key IN ({placeholders})', MODEL_PREFERENCES)
    return any(_JSON.validate_json(row[0]) == name for row in rows)


def _migrate_logfire_service_name(connection: sqlite3.Connection) -> None:
    """Move a saved Logfire `service_name` off `pydantic-clai2`, the default before the rename.

    The settings menu and project setup save every option, so the old default was saved by anyone who changed
    any of them. Any other name was chosen and stays. An older Pax that saves the old default again afterwards
    keeps it, as this runs once.
    """
    for plugin_id, declaration in connection.execute('SELECT id, declaration FROM plugins').fetchall():
        saved = _saved_declaration(declaration)
        factory, settings = saved.get('factory'), saved.get('settings')
        if (
            isinstance(factory, str)
            and _LOGFIRE_FACTORY.fullmatch(factory)
            and isinstance(settings, dict)
            and settings.get('service_name') == 'pydantic-clai2'
        ):
            settings['service_name'] = 'pydantic-ai-pax'
            connection.execute('UPDATE plugins SET declaration = ? WHERE id = ?', (setting_json(saved), plugin_id))


def _saved_declaration(declaration: str) -> dict[str, JsonValue]:
    """A stored declaration as plain JSON, read leniently: the row may come from another build."""
    try:
        return _JSON_OBJECT.validate_json(declaration)
    except ValidationError:
        return {}


def _name_taken(connection: sqlite3.Connection, name: str) -> bool:
    """Whether a saved model or an unlisted settings row owns the identity."""
    query = 'SELECT 1 FROM models WHERE name = ? UNION SELECT 1 FROM model_settings WHERE model = ?'
    return connection.execute(query, (name, name)).fetchone() is not None


def _rename_stored_model_references(connection: sqlite3.Connection, *, old: str, new: str) -> None:
    """Move references in the same transaction as the saved model and its overrides."""
    values = {
        key: _JSON.validate_json(raw)
        for key, raw in connection.execute(
            'SELECT key, value_json FROM settings WHERE key IN (?, ?, ?, ?)', MODEL_REFERENCES
        )
    }
    for key, value in renamed_references(values, old=old, new=new).items():
        connection.execute('UPDATE settings SET value_json = ? WHERE key = ?', (setting_json(value), key))
    for name, raw in connection.execute('SELECT name, models_json FROM model_chains').fetchall():
        try:
            members = _CHAIN.validate_json(raw)
        except ValidationError:
            continue
        if old in members:
            connection.execute(
                'UPDATE model_chains SET models_json = ? WHERE name = ?',
                (setting_json(renamed_members([*members], old=old, new=new)), name),
            )


def _check_model_plugin_pins(
    connection: sqlite3.Connection, *, model: str, project_pins: Iterable[tuple[str, str]]
) -> None:
    """Refuse every known plugin reference before changing any row under the rename transaction."""
    saved: list[str] = [
        pin
        for plugin_id, declaration in connection.execute('SELECT id, declaration FROM plugins')
        for pin in plugin_model_pins(plugin_id, _saved_declaration(declaration).get('settings'), model=model)
    ]
    problems: list[str] = []
    if saved:
        problems.append(
            f'Saved plugin settings: {", ".join(repr(pin) for pin in saved)}. '
            'Edit each listed plugin with /plugins configure NAME, or remove and re-add its declaration with '
            '/plugins remove NAME then /plugins add NAME MODULE JSON.'
        )
    projects: list[str] = [f'{pin!r} in {path!r}' for path, pin in project_pins]
    if projects:
        problems.append(
            f'Project plugin settings: {", ".join(projects)}. '
            'Edit the listed fields under plugins[].settings in each project file, then /reload.'
        )
    if problems:
        raise ValueError(
            f'Cannot change {model}: plugin settings still pin it. {" ".join(problems)} Nothing was changed.'
        )


def _stored_model_settings(connection: sqlite3.Connection, model: str) -> dict[str, JsonValue]:
    """A model's raw overrides under the rename transaction."""
    row = connection.execute('SELECT settings_json FROM model_settings WHERE model = ?', (model,)).fetchone()
    return _JSON_OBJECT.validate_json(row[0]) if row else {}


def _model_connection_settings(
    connection: sqlite3.Connection, model: str, exact: dict[str, JsonValue]
) -> dict[str, str]:
    """Resolve saved connection fields with ModelResolver's model, pool and default-account precedence."""
    settings: dict[str, str] = {}
    for key, names in connection_candidates(model).items():
        for name in names:
            saved = exact if name == model else _stored_model_settings(connection, name)
            if isinstance(value := saved.get(key), str):
                settings[key] = value
                break
    return settings


def _carried_model_settings(
    connection: sqlite3.Connection, *, old: str, new: str, verb: str = 'change'
) -> dict[str, JsonValue]:
    """Carry inherited saved connection bindings while moving a model's own overrides."""
    settings = _stored_model_settings(connection, old)
    before = _model_connection_settings(connection, old, settings)
    after = _model_connection_settings(connection, new, settings)
    for key in ('base_url', 'api_key'):
        if before.get(key) == after.get(key):
            continue
        if key not in before:
            raise ValueError(
                f'Cannot {verb} {old}: {new} inherits a different {key}. Set explicit connection settings first. Nothing was changed.'
            )
        settings[key] = before[key]
    return settings


def _model_connections(
    connection: sqlite3.Connection, *, old: str, new: str, live_models: Iterable[str]
) -> dict[str, dict[str, str]]:
    """Snapshot other saved or live models whose inherited connection bindings a move can affect."""
    values = {
        key: _JSON.validate_json(raw)
        for key, raw in connection.execute(
            'SELECT key, value_json FROM settings WHERE key IN (?, ?, ?, ?)', MODEL_REFERENCES
        )
    }
    models = set(live_models)
    models.update(
        row[0] for row in connection.execute('SELECT name FROM models UNION SELECT model FROM model_settings')
    )
    models.update(
        model_references(
            values,
            plugins=(
                _saved_declaration(raw).get('settings')
                for (raw,) in connection.execute('SELECT declaration FROM plugins')
            ),
        )
    )
    for (raw,) in connection.execute('SELECT models_json FROM model_chains'):
        try:
            models.update(_CHAIN.validate_json(raw))
        except ValidationError:
            continue
    models.update(
        with_profile(base_model(model), DEFAULT)
        for model in models - {old, new}
        if model.partition(':')[0].endswith(f'@{ALL}')
    )
    connections: dict[str, dict[str, str]] = {}
    for model in models - {old, new}:
        if base_model(model) not in (base_model(old), base_model(new)):
            continue
        try:
            parse_model(model)
        except ValueError:
            continue
        connections[model] = _model_connection_settings(connection, model, _stored_model_settings(connection, model))
    return connections

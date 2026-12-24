"""Accounts: every signed-in account per provider, in the order `@*` tries them.

The settings database keeps only the order, a label, and which plugin sign-in owns an account. Logins
Pax keeps in its credential store are found from their files, so ones made before accounts existed
appear too; a plugin or Claude Code keeps its own tokens, so its accounts are the ones signed in through `/login`.
The `accounts` setting lists accounts first, in its order, with their labels and model settings.
"""

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache

from pydantic import JsonValue

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config import AccountSettings
from pydantic_ai_pax.config.api_keys import forget_connection, referenced_key_name
from pydantic_ai_pax.config.credential_store import has_credentials, load_credentials, profile_accounts
from pydantic_ai_pax.config.settings_store import SettingsStore, StoredAccount
from pydantic_ai_pax.models import CONNECTIONS, DEPRECATED_CONNECTIONS, LOGINS, claude_code, hosted
from pydantic_ai_pax.models.profiles import ALL, DEFAULT, account, parse_model, provider_of, with_profile
from pydantic_ai_pax.plugins import PluginLogin


@dataclass(frozen=True, kw_only=True)
class Account:
    """One account as `/accounts` shows it."""

    provider: str
    profile: str | None
    label: str | None
    plugin_login: str | None
    signed_in: bool
    listed: bool = False
    """Whether the `accounts` setting lists it."""

    @property
    def login(self) -> str:
        """What `/login` takes to sign it in again: `openai-codex@work`, or a plugin's `claude@work`."""
        return account(self.plugin_login or self.provider, self.profile)

    @property
    def name(self) -> str:
        """Its label, else its profile, else `default`."""
        return self.label or self.profile or 'default'

    @property
    def keeper(self) -> str | None:
        """What still holds the sign-in once the account leaves the list; `None` when Pax ends it.

        The default Claude Code login is the one the user's own `claude` runs on, so Pax leaves it signed in.
        """
        if self.plugin_login == claude_code.ACCOUNT:
            return None if self.profile else 'Claude Code'
        return None if self.plugin_login is None else 'Its plugin'

    def model(self, name: str) -> str:
        """`name` run on this account, such as `openai-codex@work:gpt-6-astra`."""
        return with_profile(f'{self.provider}:{name}', self.profile)

    def pinned(self, name: str) -> str:
        """`name` on this account alone, even while `accounts.pool` pools plain names: the default is `@default`."""
        return with_profile(f'{self.provider}:{name}', self.profile or DEFAULT)


def accounts(store: SettingsStore, listed: Sequence[AccountSettings] = ()) -> list[Account]:
    """Every account by provider, `listed` ones first in their order, then the rest in the saved order.

    Logins found in the credential store are saved first, so they keep their place. A listed account
    Pax has no record of is signed out, as nothing is looked up under a name a settings file chose,
    unless it is a core provider's default account whose API key environment variable is set.
    """
    for provider, profile in _found():
        store.add_account(StoredAccount(provider=provider, profile=profile))
    places = {(item.provider, item.profile): (index, item) for index, item in enumerate(listed)}
    rows = store.accounts()
    saved = {(row.provider, row.profile) for row in rows}
    rows += [
        StoredAccount(provider=item.provider, profile=item.profile)
        for item in listed
        if (item.provider, item.profile) not in saved
    ]
    rows.sort(key=lambda row: (row.provider, places.get((row.provider, row.profile), (len(places),))[0]))
    found: list[Account] = []
    for row in rows:
        place = places.get((row.provider, row.profile))
        found.append(
            Account(
                provider=row.provider,
                profile=row.profile,
                label=(place and place[1].label) or row.label,
                plugin_login=row.plugin_login,
                signed_in=_signed_in(row) if (row.provider, row.profile) in saved else _environment(row),
                listed=place is not None,
            )
        )
    return found


def signed_in_profiles(store: SettingsStore) -> list[Account]:
    """Saved named-profile accounts that are signed in, without the lookup for new logins that `accounts` saves."""
    return [
        Account(
            provider=row.provider, profile=row.profile, label=row.label, plugin_login=row.plugin_login, signed_in=True
        )
        for row in store.accounts()
        if row.profile and _signed_in(row)
    ]


def _signed_in(row: StoredAccount) -> bool:
    return row.plugin_login is not None or has_credentials(account=account(row.provider, row.profile))


def _environment(row: StoredAccount) -> bool:
    """Whether `row` is a core provider's default account with its API key variable set; no SDK is built to check."""
    from pydantic_ai_pax.models.key_profiles import key_variables
    from pydantic_ai_pax.models.model_catalog import runnable_providers

    if row.profile is not None or row.provider in (*LOGINS, *CONNECTIONS):
        return False
    if row.provider not in runnable_providers():
        return False
    if row.provider.startswith('gateway/'):
        # As `gateway_provider()` reads it: a `LOGFIRE_API_KEY` counts only on its own terms (its own region's
        # Gateway, no custom base URL, no self-hosted Logfire), so an unusable Gateway account stays signed out
        # instead of failing when the pool builds it.
        from pydantic_ai.providers.gateway import api_key_from_env

        return bool(api_key_from_env())
    return row.provider in runnable_providers() and any(os.environ.get(name) for name in key_variables(row.provider))


def _found() -> list[tuple[str, str | None]]:
    defaults = (*LOGINS, *CONNECTIONS, *hosted.ENDPOINTS)
    found: list[tuple[str, str | None]] = [
        (provider, None) for provider in defaults if has_credentials(account=provider)
    ]
    for name in profile_accounts():
        provider, _, profile = name.rpartition('@')
        found.append((provider, profile))
    return found


def pool(store: SettingsStore, provider: str, listed: Sequence[AccountSettings] = ()) -> list[Account]:
    """The signed-in accounts `PROVIDER@*` tries, in order."""
    return pooled(accounts(store, listed), provider)


def pooled(found: Iterable[Account], provider: str) -> list[Account]:
    """The signed-in accounts of `provider` in `found`; only listed ones once the `accounts` setting lists any."""
    mine = [item for item in found if item.provider == provider]
    only_listed = any(item.listed for item in mine)
    return [item for item in mine if item.signed_in and (item.listed or not only_listed)]


def movable(found: Iterable[Account], item: Account) -> list[Account]:
    """The accounts of `item`'s provider that `/accounts` reorders: those `accounts.list` leaves out."""
    return [other for other in found if other.provider == item.provider and not other.listed]


def move(store: SettingsStore, found: Sequence[Account], item: Account, offset: int) -> None:
    """Move `item` `offset` places among its `movable` siblings, leaving listed accounts where they are."""
    fixed = [other.profile for other in found if other.provider == item.provider and other.listed]
    store.move_account(provider=item.provider, profile=item.profile, offset=offset, fixed=fixed)


def account_settings(listed: Sequence[AccountSettings], model: str) -> dict[str, JsonValue]:
    """The `accounts` setting's model settings for the one account `model` runs on; none for a pool or chain."""
    try:
        ref = parse_model(model)
    except ValueError:
        return {}
    if ref.profile == ALL:
        return {}
    name = account(ref.provider, None if ref.profile == DEFAULT else ref.profile)
    return next((dict(item.settings) for item in listed if item.account == name), dict[str, JsonValue]())


def plugin_provider(name: str, plugin: PluginLogin) -> str:
    """The model prefix a plugin sign-in unlocks."""
    return provider_of(plugin.models[0]) if plugin.models else name


def login_target(item: Account, plugins: Mapping[str, PluginLogin]) -> str:
    """What `/login` takes for `item`, including a plugin account the settings list before its first sign-in."""
    if item.plugin_login is None:
        for name, plugin in plugins.items():
            if plugin_provider(name, plugin) == item.provider:
                return account(name, item.profile)
    return item.login


def remember(
    store: SettingsStore, *, login: str, profile: str | None, plugin: PluginLogin | None = None, external: bool = False
) -> None:
    """Record a sign-in that succeeded, under the model prefix it unlocks.

    `external` records a sign-in Pax keeps no credentials for, such as Claude Code's, as a plugin's is.
    """
    if plugin is None:
        store.add_account(StoredAccount(provider=login, profile=profile, plugin_login=login if external else None))
        return
    store.add_account(
        StoredAccount(provider=plugin_provider(plugin.name, plugin), profile=profile, plugin_login=plugin.name)
    )


def sign_out(store: SettingsStore, item: Account) -> str:
    """Forget the account and end its sign-in, unless `item.keeper` holds it.

    A Claude Code profile stays listed when its logout fails, so signing out can be tried again.
    A `/keys` entry the connection referenced stays there, as other connections may use it; the message says so.
    """
    if not any((row.provider, row.profile) == (item.provider, item.profile) for row in store.accounts()):
        return f'{item.login} is only listed in accounts.list; there is nothing to sign out of.'
    message = ''
    if item.plugin_login == claude_code.ACCOUNT and item.keeper is None:
        try:
            message = claude_code.logout(item.profile)
        except UserError as exc:
            return f'{item.login} stays in the list, as signing out failed. {exc}'
    store.remove_account(provider=item.provider, profile=item.profile)
    if item.keeper is not None:
        return f'Removed {item.login} from the list. {item.keeper} keeps the sign-in; use its own logout to end it.'
    if message:
        return message
    name = account(item.provider, item.profile)
    key = _referenced_key(name)
    forget_connection(account=name)
    if key is None:
        return f'Signed out of {item.login}.'
    return f'Signed out of {item.login}. Its key {key} stays in /keys; delete it there if nothing else needs it.'


def _referenced_key(account: str) -> str | None:
    """The `/keys` entry a saved connection references, if any."""
    try:
        raw = load_credentials(account=account)
        return referenced_key_name(raw) if raw else None
    except (UserError, ValueError):
        return None  # An inline key, or an unreadable connection: nothing in `/keys` to mention.


@dataclass(frozen=True, kw_only=True)
class LoginChoice:
    """A provider `/accounts` can add an account to."""

    login: str
    """The `/login` name."""
    provider: str
    """The model prefix the account runs."""
    kind: str
    """`subscription`, `connection`, `plugin`, or `api key`; a core API-key provider's default is the environment."""
    profiles: bool
    """Whether it can have more than the default account."""

    @property
    def has_default(self) -> bool:
        """Whether the account without a profile is one Pax signs in, rather than the environment's key."""
        return self.kind != 'api key' or self.provider in hosted.ENDPOINTS


def login_choices(plugins: Mapping[str, PluginLogin]) -> list[LoginChoice]:
    """Sign-ins first, then connections, then providers that take an API key."""
    choices = [LoginChoice(login=name, provider=name, kind='subscription', profiles=True) for name in LOGINS]
    for name, plugin in sorted(plugins.items()):
        choices.append(
            LoginChoice(
                login=name,
                provider=plugin_provider(name, plugin),
                kind='plugin',
                profiles=plugin.profile_handler is not None,
            )
        )
    choices += [
        LoginChoice(login=name, provider=name, kind='connection', profiles=True)
        for name in CONNECTIONS
        if name not in DEPRECATED_CONNECTIONS
    ]
    taken = {choice.provider for choice in choices} | set(DEPRECATED_CONNECTIONS)
    choices += [
        LoginChoice(login=name, provider=name, kind='api key', profiles=True)
        for name in _keyed_providers()
        if name not in taken
    ]
    return choices


@cache
def _keyed_providers() -> tuple[str, ...]:
    """Providers whose installed SDK takes an API key. Imports each provider once, so it is cached."""
    from pydantic_ai_pax.models.key_profiles import keyed_provider
    from pydantic_ai_pax.models.model_catalog import runnable_providers

    names: list[str] = []
    for name in sorted(runnable_providers()):
        try:
            if keyed_provider(name) is not None:
                names.append(name)
        except ImportError:
            continue  # Its SDK is not installed here.
    return tuple(names)

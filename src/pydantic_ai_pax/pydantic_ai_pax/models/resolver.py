"""Model names to models: provider integrations loaded on demand, accounts, profiles, and `chain:` fallbacks."""

import os
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Literal, Self, TypeVar

from anyio import CancelScope, Lock, to_thread
from rich.console import Console

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai_pax.config import AccountSettings, Settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import CONNECTIONS, COPILOT_ENV_TOKENS, LOGINS, claude_code, hosted
from pydantic_ai_pax.models.profiles import ALL, DEFAULT, ModelRef, base_model, parse_model, with_profile
from pydantic_ai_pax.plugins import (
    ModelProvider,
    PluginLogin,
    _runs_already,  # pyright: ignore[reportPrivateUsage] -- same package
)
from pydantic_ai_pax.plugins.menus import Dialogs, SettingsMenu

if TYPE_CHECKING:
    from pydantic_ai.providers.openai_codex import OpenAICodexProvider
    from pydantic_ai_pax.auth import CodexAuth
    from pydantic_ai_pax.models.accounts import Account

SavedT = TypeVar('SavedT')


def _parse(name: str) -> ModelRef:
    """Split a model name, reporting a malformed profile as a `UserError` that names the model."""
    try:
        return parse_model(name)
    except ValueError as exc:
        raise UserError(f'{name}: {exc}') from None


def no_endpoint(provider: str) -> UserError:
    """The error for a `base_url` saved for a provider, or a chain, that cannot take one."""
    return UserError(f'{provider} has no endpoint to override. Reset base_url in /model settings.')


def no_api_key(provider: str) -> UserError:
    """The error for an `api_key` saved for a provider that takes its key some other way."""
    return UserError(f'{provider} takes no API key from /model settings. Reset api_key in /model settings.')


def _check_built(provider: str, built: Mapping[str, str], *, plugin: bool) -> None:
    """Fail when `/model settings` saved a `base_url` or `api_key` that `provider`'s models are not built with."""
    plugin = plugin or provider == claude_code.ACCOUNT  # Claude Code signs in for itself, as a plugin does.
    if plugin and 'base_url' in built:
        raise no_endpoint(provider)
    if 'api_key' in built:
        from pydantic_ai_pax.models.key_profiles import takes_key

        if plugin or not takes_key(provider):
            raise no_api_key(provider)


def _check_saved(store: SettingsStore, name: str) -> None:
    """Fail as resolving `name` does when `/model settings` saved a `base_url` or `api_key` it can't run with."""
    from pydantic_ai_pax.models.chains import chain_name

    saved = store.model_settings(name)
    if chain_name(name) is not None:
        if isinstance(saved.get('base_url'), str):
            raise no_endpoint(name)
        if isinstance(saved.get('api_key'), str):
            raise no_api_key(name)
    elif _parse(name).profile == ALL and isinstance(saved.get('api_key'), str):
        raise no_api_key(name)  # Each pooled account keeps its own key.


def _saved_api_key(store: SettingsStore, name: str) -> str | None:
    """The `/keys` entry saved for `name`, or for its plain `PROVIDER:NAME` on the default account it replaces."""
    value = store.model_settings(name).get('api_key')
    if isinstance(value, str):
        return value
    if parse_model(name).profile == DEFAULT:
        plain = store.model_settings(base_model(name)).get('api_key')
        return plain if isinstance(plain, str) else None
    return None


def _saved_base_url(store: SettingsStore, name: str) -> str | None:
    """The endpoint saved for `name`, or else for its pooled `PROVIDER@*:NAME` or plain `PROVIDER:NAME`."""
    plain = base_model(name)
    for candidate in dict.fromkeys((name, with_profile(plain, ALL), plain)):
        if isinstance(value := store.model_settings(candidate).get('base_url'), str):
            return value
    return None


def _saved_reasoning_efforts(store: SettingsStore, name: str) -> list[str] | None:
    """The reasoning efforts the server declared for `name`, saved as its defaults when it connected."""
    declared = store.model_settings(name).get('reasoning_efforts')
    return [effort for effort in declared if isinstance(effort, str)] if isinstance(declared, list) else None


def saved_key_names() -> frozenset[str]:
    """The names of the `/keys` entries, read once; none when the key store can't be read."""
    from pydantic_ai_pax.config.api_keys import load_keys

    try:
        return frozenset(load_keys())
    except UserError:
        return frozenset()


def _saved_key_runs(store: SettingsStore, ref: ModelRef, *, name: str, key: str, keys: Collection[str]) -> bool | None:
    """Whether the `/keys` entry `key` saved for `name` runs it, or `None` when it still needs its connection."""
    if key not in keys:
        return False
    # A compatible connection's model still needs the connection's endpoint unless it saves its own.
    if ref.provider == 'openrouter' or ref.provider not in CONNECTIONS or _saved_base_url(store, name) is not None:
        return True
    return None


def _credential_usable(account_name: str, *, keys: Collection[str], checked: dict[str, bool]) -> bool:
    """Whether `account_name` has stored credentials whose `KeyReference`, if any, still exists in `keys`.

    Each distinct `account_name` is read once per filter pass, cached in `checked`.
    """
    if (cached := checked.get(account_name)) is not None:
        return cached
    from keyring.errors import KeyringError

    from pydantic_ai_pax.config.api_keys import referenced_key_name
    from pydantic_ai_pax.config.credential_store import has_credentials, load_credentials

    usable = False
    if has_credentials(account=account_name):
        try:
            raw = load_credentials(account=account_name)
            key_name = None if raw is None else referenced_key_name(raw)
            usable = raw is not None and (key_name is None or key_name in keys)
        except (KeyringError, UserError, OSError, ValueError):
            usable = False
    checked[account_name] = usable
    return usable


def _default_account_has_credentials(
    ref: ModelRef,
    *,
    store: SettingsStore,
    has_override_key: bool,
    keys: Collection[str],
    checked: dict[str, bool],
) -> bool:
    """Whether the default account of `ref.provider` has usable credentials."""
    from pydantic_ai_pax.config.credential_store import has_credentials

    if ref.provider == claude_code.ACCOUNT:
        # Claude Code keeps its own login: Pax records the account at `/login`, as it does a plugin's.
        return any(
            row.provider == ref.provider and row.profile is None and row.plugin_login is not None
            for row in store.accounts()
        )
    if ref.provider == 'github-copilot':
        return has_credentials(account=ref.provider) or any(os.getenv(var) for var in COPILOT_ENV_TOKENS)
    if ref.provider in LOGINS:
        return has_credentials(account=ref.provider)
    if ref.provider in CONNECTIONS:
        if has_override_key:
            return has_credentials(account=ref.provider)
        return _credential_usable(ref.provider, keys=keys, checked=checked)
    if ref.provider in hosted.ENDPOINTS and not has_override_key and has_credentials(account=ref.provider):
        return _credential_usable(ref.provider, keys=keys, checked=checked)
    return True


def _account_has_credentials(
    store: SettingsStore,
    ref: ModelRef,
    *,
    name: str,
    keys: Collection[str],
    checked: dict[str, bool],
) -> bool:
    """Whether the single account named by `ref` has stored, env, or model-level credentials."""
    from pydantic_ai_pax.config.credential_store import has_credentials
    from pydantic_ai_pax.models.profiles import account

    has_override_key = False
    if (key := _saved_api_key(store, name)) is not None and ref.provider not in LOGINS:
        keyed = _saved_key_runs(store, ref, name=name, key=key, keys=keys)
        if keyed is not None:
            return keyed
        has_override_key = True
    if ref.profile in (None, DEFAULT):
        return _default_account_has_credentials(
            ref, store=store, has_override_key=has_override_key, keys=keys, checked=checked
        )
    acct = account(ref.provider, ref.profile)
    stored = (
        has_credentials(account=acct)
        if has_override_key or ref.provider in LOGINS
        else _credential_usable(acct, keys=keys, checked=checked)
    )
    return stored or any(
        row.provider == ref.provider and row.profile == ref.profile and row.plugin_login is not None
        for row in store.accounts()
    )


def _pooling(
    ref: ModelRef, *, pool_accounts: bool, listed_accounts: Sequence[AccountSettings]
) -> Literal['all', 'several'] | None:
    """How `ref` runs across accounts, as `ModelResolver._accounts` and the delegate filter both decide it.

    `'all'` runs on every pooled account, `'several'` on them once two or more are signed in, and `None` on
    the one account `ref` names. A pooled name whose provider `accounts.list` lists runs on those accounts alone, as `@*` does.
    """
    listed = any(item.provider == ref.provider for item in listed_accounts)
    if ref.profile == ALL or (ref.profile is None and listed and pool_accounts):
        return 'all'
    if ref.profile is None and ref.provider and pool_accounts:
        return 'several'
    return None


def _pool_member_usable(
    store: SettingsStore,
    member: 'Account',
    *,
    model_name: str,
    keys: Collection[str],
    checked: dict[str, bool],
) -> bool:
    """Whether a pooled `Account` can run `model_name`, by the same rule as a single account."""
    pinned = member.pinned(model_name)
    return _account_has_credentials(store, parse_model(pinned), name=pinned, keys=keys, checked=checked)


def _pool_has_credentials(
    store: SettingsStore,
    ref: ModelRef,
    *,
    pool_accounts: bool,
    listed_accounts: Sequence[AccountSettings],
    keys: Collection[str],
    checked: dict[str, bool],
) -> bool | None:
    """`bool` when `ref` resolves through account pooling, else `None` to check a single account."""
    from pydantic_ai_pax.models.accounts import pool

    mode = _pooling(ref, pool_accounts=pool_accounts, listed_accounts=listed_accounts)
    if mode is None:
        return None
    members = pool(store, ref.provider, listed_accounts)
    if mode == 'several' and len(members) <= 1:
        return None
    return bool(members) and all(
        _pool_member_usable(store, member, model_name=ref.name, keys=keys, checked=checked) for member in members
    )


def model_has_credentials(
    store: SettingsStore,
    name: str,
    *,
    pool_accounts: bool = False,
    listed_accounts: Sequence[AccountSettings] = (),
    chains: Mapping[str, Sequence[str]] | None = None,
    keys: Collection[str] | None = None,
    checked_accounts: dict[str, bool] | None = None,
) -> bool:
    """Whether `name` can run with the signed-in accounts, env tokens, and saved keys under `store`.

    Shares `ModelResolver`'s account pooling, saved-setting lookups and refusals, without building a model.
    `keys` are the `/keys` entry names, as `saved_key_names` reads them once for a pass over many models.
    `checked_accounts` caches each account's decrypted credential check across one filter pass.
    """
    from pydantic_ai_pax.models.chains import chain_name

    all_chains = store.chains() if chains is None else chains
    keys = saved_key_names() if keys is None else keys
    checked = {} if checked_accounts is None else checked_accounts
    try:
        _check_saved(store, name)
    except (UserError, ValueError):
        return False
    if (chain := chain_name(name)) is not None:
        # Resolving a chain builds every member, so one unusable member fails it.
        members = all_chains.get(chain)
        return bool(members) and all(
            model_has_credentials(
                store,
                member,
                pool_accounts=pool_accounts,
                listed_accounts=listed_accounts,
                chains=all_chains,
                keys=keys,
                checked_accounts=checked,
            )
            for member in members
        )
    # `_check_saved` above has already refused a name that doesn't parse.
    ref = parse_model(name)
    if not ref.provider:
        return True
    built: dict[str, str] = {}
    if _saved_api_key(store, name) is not None:
        built['api_key'] = ''
    if _saved_base_url(store, name) is not None:
        built['base_url'] = ''
    if built:
        try:
            # A plugin can't take a prefix Pax already runs, so any other prefix is a plugin's.
            _check_built(ref.provider, built, plugin=not _runs_already(ref.provider))
        except UserError:
            return False
    if (
        pooled := _pool_has_credentials(
            store,
            ref,
            pool_accounts=pool_accounts,
            listed_accounts=listed_accounts,
            keys=keys,
            checked=checked,
        )
    ) is not None:
        return pooled
    return _account_has_credentials(store, ref, name=name, keys=keys, checked=checked)


class CodexProviderHold:
    """Hold one entry on each cached Codex provider until closed, so turns exiting a model leave it open."""

    def __init__(self, providers: 'dict[str, OpenAICodexProvider]') -> None:
        self.providers = providers
        self._held: dict[OpenAICodexProvider, AsyncExitStack] = {}
        self._lock = Lock()

    async def hold(self, provider: 'OpenAICodexProvider') -> 'OpenAICodexProvider':
        """Enter `provider` once while it is cached, leaving it open until `release` or `aclose`."""
        async with self._lock:
            if provider in self.providers.values():
                await self._enter(provider)
        return provider

    async def release(self, provider: 'OpenAICodexProvider') -> None:
        """Drop the hold on `provider`, closing it once nothing else has it entered, even if it was never held."""
        with CancelScope(shield=True):
            async with self._lock:
                await self._enter(provider)
                await self._held.pop(provider).aclose()

    async def aclose(self) -> None:
        """Close every held provider and any cached provider created synchronously without being entered."""
        with CancelScope(shield=True):
            async with self._lock, AsyncExitStack() as stack:
                try:
                    for provider in self.providers.values():
                        await self._enter(provider)
                finally:
                    self.providers.clear()
                    for held in self._held.values():
                        stack.push_async_callback(held.aclose)
                    self._held.clear()

    async def _enter(self, provider: 'OpenAICodexProvider') -> None:
        if provider not in self._held:
            stack = AsyncExitStack()
            await stack.enter_async_context(provider)
            self._held[provider] = stack

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()


@dataclass(kw_only=True)
class ModelResolver:
    """Load provider integrations on demand, retaining Codex authentication per conversation."""

    console: Console
    plugins: Callable[[], Mapping[str, ModelProvider]] = lambda: {}
    """Model prefixes registered by loaded plugins, read per resolution so enabling one applies at once."""
    logins: Callable[[], Mapping[str, PluginLogin]] = lambda: {}
    """Sign-ins registered by loaded plugins, read per `/login` like `plugins`."""
    store: SettingsStore | None = None
    """Where a plugin sign-in saves its models."""
    settings: Callable[[], Settings] = Settings
    """The session's settings, such as `accounts.pool`, read per resolution so `/set` applies to the next run."""
    select_default: Callable[[str], bool] = lambda model: False
    """Select a model a sign-in prefers when the session has none chosen; whether it did."""
    codex_providers: 'dict[str, OpenAICodexProvider]' = field(default_factory=dict[str, 'OpenAICodexProvider'])
    """The native Codex provider per account, which the process's sessions share; sign-ins prompt on `console`."""
    hold_codex_provider: 'Callable[[OpenAICodexProvider], Awaitable[OpenAICodexProvider]] | None' = None
    """Hold one entry on a cached Codex provider until it is released or the process closes."""
    release_codex_provider: 'Callable[[OpenAICodexProvider], Awaitable[None]] | None' = None
    """Release a dropped Codex provider's hold, closing it."""
    _auth: 'CodexAuth | None' = None

    def codex_auth(self) -> 'CodexAuth':
        if self._auth is None:
            from pydantic_ai_pax.auth import CodexAuth

            self._auth = CodexAuth(
                self.console,
                providers=self.codex_providers,
                hold=self.hold_codex_provider,
                release=self.release_codex_provider,
            )
        return self._auth

    async def login(self, args: list[str], dialogs: Dialogs | None = None) -> str:
        """`/login`; `dialogs` asks wherever a menu was opened, such as the web UI, instead of the terminal."""
        from pydantic_ai_pax.auth import login_command

        return await login_command(
            args,
            codex=self.codex_auth(),
            plugins=self.logins(),
            store=self.store,
            dialogs=dialogs,
            select_default=self.select_default,
        )

    def accounts_menu(self) -> SettingsMenu:
        """`/accounts` (and bare `/login`) as a declared menu, signing in through the dialogs it is shown with."""
        from pydantic_ai_pax.ui.menus.accounts_menu import accounts_settings_menu

        if self.store is None:  # pragma: no cover -- the shell always has a store.
            raise ValueError('Accounts need a settings database.')
        return accounts_settings_menu(
            self.store,
            sign_in=lambda target, dialogs: self.login([target], dialogs),
            plugins=self.logins,
            listed=self.settings().accounts,
            # Read when an account signs out, on the loop: the menu itself is built in a worker thread.
            forget=lambda account: self.codex_auth().forget(account),
        )

    async def resolve(self, name: str) -> Model | str:
        """Build `PROVIDER[@PROFILE]:NAME` or `chain:NAME`; a core model without a profile stays a string.

        A name that runs on several models, as `expand` lists them, is a `FallbackModel` that also falls
        back on a refusal, for running outside a session, whose runs use the `ModelFallback` capability.
        """
        from pydantic_ai.exceptions import ContentFilterError, ModelAPIError
        from pydantic_ai.models.fallback import FallbackModel

        probed: dict[str, Model | str] = {}
        names = await self._expand(name, probed)
        first, *rest = [probed.pop(model, None) or await self._one_account(model) for model in names]
        return FallbackModel(first, *rest, fallback_on=(ModelAPIError, ContentFilterError)) if rest else first

    async def expand(self, name: str) -> list[str]:
        """The models `name` runs on in order, each on one account: a chain's, or every pooled account's.

        While `accounts.pool` is on, a name without a profile runs on every signed-in account, as `@*`
        does, once its provider has two or more; `@default` runs the default account alone.
        """
        return await self._expand(name, {})

    async def _expand(self, name: str, probed: dict[str, Model | str]) -> list[str]:
        """`expand`, keeping in `probed` the plugin account models built to check they can run."""
        from pydantic_ai_pax.models.chains import chain_name

        chain = chain_name(name)
        # Only a chain or an `@*` name can be refused for what `/model settings` saved for it.
        if (store := self.store) is not None and (chain is not None or _parse(name).profile == ALL):
            await to_thread.run_sync(partial(_check_saved, store, name), abandon_on_cancel=True)
        if chain is not None:
            return [member for model in self._chain(chain) for member in await self._expand(model, probed)]
        ref = _parse(name)
        members = await self._accounts(ref, probed)
        return [member.pinned(ref.name) for member in members] if members else [name]

    def _chain(self, chain: str) -> list[str]:
        """The models of a saved or configured chain, in order."""
        from pydantic_ai_pax.models.chains import chains

        if not (models := chains(self.store, self.settings()).get(chain)):
            raise UserError(f'No chain named {chain}. Create one with /model chains.')
        return models

    async def _accounts(self, ref: ModelRef, probed: dict[str, Model | str]) -> 'list[Account]':
        """The accounts `@*`, or a pooled name without a profile, runs on; none for a name on one account.

        A pooled name whose provider `accounts.list` lists runs on those accounts alone, as `@*` does.
        """
        settings = self.settings()
        mode = _pooling(ref, pool_accounts=settings.pool_accounts, listed_accounts=settings.accounts)
        if mode == 'all':
            if not (members := await self._pool(ref.provider)):
                raise UserError(f'No {ref.provider} account is signed in. Add one with /accounts.')
            return await self._usable(ref, members, probed)
        if mode == 'several':
            members = await self._pool(ref.provider)
            return await self._usable(ref, members, probed) if len(members) > 1 else []
        return []

    async def _one_account(self, name: str) -> Model | str:
        """Build a model on the one account it names, the default one when it names none or `@default`."""
        ref = _parse(name)
        built = await self._built(name)
        endpoint = {'base_url': built['base_url']} if 'base_url' in built else {}
        if ref.profile == DEFAULT:
            name = base_model(name)
            ref = _parse(name)
        provider = self.plugins().get(ref.provider)
        _check_built(ref.provider, built, plugin=provider is not None)
        if ref.provider in (*CONNECTIONS, 'github-copilot'):
            from pydantic_ai_pax.models import compatible, github_copilot, openrouter

            build = {'openrouter': openrouter.model, 'github-copilot': github_copilot.model}.get(
                ref.provider, compatible.model
            )
            if build is compatible.model and (efforts := await self._reasoning_efforts(name)):
                return await to_thread.run_sync(
                    partial(compatible.model, name, reasoning_efforts=efforts, **built), abandon_on_cancel=True
                )
            return await to_thread.run_sync(partial(build, name, **built), abandon_on_cancel=True)
        if ref.provider == 'openai-codex':
            auth = self.codex_auth()
            return await auth.model(name, **endpoint)
        if provider is not None:
            if ref.profile is None:
                resolve = partial(provider.resolve, ref.name)
            elif provider.resolve_profile is not None:
                resolve = partial(provider.resolve_profile, ref.name, ref.profile)
            else:
                raise UserError(f'{ref.provider} does not support profiles. Use {ref.provider}:{ref.name}.')
            model = await to_thread.run_sync(resolve, abandon_on_cancel=True)
            if ref.provider == 'claude-code':
                from pydantic_ai_pax.models.retry_after import limit_retry_after

                limit_retry_after(model=model)
            return model
        if ref.provider == claude_code.ACCOUNT:
            return await to_thread.run_sync(partial(claude_code.model, name), abandon_on_cancel=True)
        if ref.profile is not None or built or ref.provider in hosted.ENDPOINTS:
            from pydantic_ai_pax.models import key_profiles

            return await to_thread.run_sync(partial(key_profiles.model, name, **built), abandon_on_cancel=True)
        return name

    async def _built(self, name: str) -> dict[str, str]:
        """The `base_url` and `api_key` saved for building `name`, when set."""
        built = {'base_url': await self._base_url(name), 'api_key': await self._api_key(name)}
        return {setting: value for setting, value in built.items() if value is not None}

    async def _base_url(self, name: str) -> str | None:
        """The endpoint saved for `name`, or else for its pooled `PROVIDER@*:NAME` or plain `PROVIDER:NAME`."""
        return await self._read(_saved_base_url, name)

    async def _api_key(self, name: str) -> str | None:
        """The `/keys` entry saved for `name`, or for its plain `PROVIDER:NAME` on the default account it replaces."""
        return await self._read(_saved_api_key, name)

    async def _reasoning_efforts(self, name: str) -> list[str] | None:
        """The reasoning efforts the server declared for `name`, saved as its defaults when it connected."""
        return await self._read(_saved_reasoning_efforts, name)

    async def _read(self, read: Callable[[SettingsStore, str], SavedT | None], name: str) -> SavedT | None:
        """`read(store, name)` off the loop; `None` without a settings store."""
        if (store := self.store) is None:
            return None
        return await to_thread.run_sync(partial(read, store, name), abandon_on_cancel=True)

    async def _pool(self, provider: str) -> 'list[Account]':
        """The provider's signed-in accounts, in `/accounts` order; none without a settings store."""
        from pydantic_ai_pax.models.accounts import pool

        store, listed = self.store, self.settings().accounts
        return await to_thread.run_sync(lambda: pool(store, provider, listed), abandon_on_cancel=True) if store else []

    async def _usable(self, ref: ModelRef, members: 'list[Account]', probed: dict[str, Model | str]) -> 'list[Account]':
        """The `members` that can run `ref`, keeping each plugin account's model in `probed`.

        A plugin keeps its own tokens, so `/accounts` still lists a plugin account once they are gone. Building
        the model on it is what tells: the plugin raises `UserError` asking to sign in, and the pool skips it.
        When none is left, the first such error is raised, as it says what to do.
        """
        usable: list[Account] = []
        error: UserError | None = None
        for item in members:
            if item.plugin_login is not None:
                name = item.pinned(ref.name)
                try:
                    probed[name] = await self._one_account(name)
                except UserError as exc:
                    error = error or exc
                    continue
            usable.append(item)
        if not usable and error is not None:
            raise error
        return usable

    async def accounts(self, args: list[str]) -> str:
        """`/accounts`: list, add, rename, reorder, and sign out of accounts."""
        from pydantic_ai_pax.models.usage import usage_fetcher
        from pydantic_ai_pax.ui.menus.accounts_menu import open_accounts_menu

        if args:
            raise ValueError('Usage: /accounts (opens the menu)')
        if self.store is None:  # pragma: no cover -- the shell always has a store.
            raise ValueError('Accounts need a settings database.')
        auth = self.codex_auth()
        return await open_accounts_menu(
            self.store,
            login=self.login,
            plugins=self.logins,
            forget=auth.forget,
            listed=self.settings().accounts,
            usage=lambda item: usage_fetcher(
                item, codex=lambda login: auth.hold_provider(auth.account_provider(login)), plugins=self.logins()
            ),
        )

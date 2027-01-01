"""Subscription login dispatch and Codex OAuth credential management."""

import asyncio
import secrets
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from urllib.parse import parse_qs, urlparse

import anyio
from anyio import fail_after
from pydantic import TypeAdapter, ValidationError
from rich.console import Console
from rich.style import Style
from rich.text import Text
from termflow.tui import MenuBuilder, MenuItem

from pydantic_ai.exceptions import UserError
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.providers.openai_codex import (
    OpenAICodexCredentials,
    OpenAICodexCredentialSource,
    OpenAICodexOAuthFlow,
    OpenAICodexProvider,
)
from pydantic_ai_pax.browser_login import callback_or_paste
from pydantic_ai_pax.config.credential_store import (
    has_credentials,
    load_credentials,
    replace_credentials,
    save_credentials,
    storage_summary,
)
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import (
    LOGIN_ALIASES,
    SignInCancelled,
    claude_code,
    codex as codex_models,
    github_copilot,
    login_names,
)
from pydantic_ai_pax.models.accounts import remember
from pydantic_ai_pax.models.profiles import ALL, DEFAULT, account, parse_model, split_profile, with_profile
from pydantic_ai_pax.plugins import PluginLogin
from pydantic_ai_pax.plugins.menus import Dialogs
from pydantic_ai_pax.ui.browser import open_browser
from pydantic_ai_pax.ui.menus.field_menu import TERMINAL, Runners
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, remote_dialogs, run_worker
from pydantic_ai_pax.ui.prompt import line_input
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.rendering import markdown_style

CODEX = 'openai-codex'
_CREDENTIALS = TypeAdapter(OpenAICodexCredentials)
_PASTE_PROMPT = 'Paste the URL the browser lands on (or finish there): '
_NOT_CONNECTED = (
    f'Codex is not connected. Run /login {CODEX} to sign in with ChatGPT, /login to see every other sign-in '
    f'(such as {github_copilot.ACCOUNT}), or /model add to use another provider with an API key '
    '(saved with /keys or set in its environment variable).'
)
"""Where a first run lands on the default Codex model: every way in, so none is forced."""

ReadLine = Callable[[str], Awaitable[str | None]]
"""Read one line after showing a prompt; `None` when the user cancels."""


async def login_command(
    args: list[str],
    *,
    codex: 'CodexAuth',
    plugins: Mapping[str, PluginLogin] | None = None,
    store: SettingsStore | None = None,
    runners: Runners = TERMINAL,
    dialogs: Dialogs | None = None,
    select_default: Callable[[str], bool] = lambda model: False,
) -> str:
    """`/login NAME[@PROFILE]` signs in to Pax's subscriptions or one a plugin adds; bare `/login` asks which.

    `@PROFILE` signs in another account, used by models named `PROVIDER@PROFILE:MODEL`. Providers that
    take an API key or a connection (`openrouter`, `openai-compatible`, `openai`, ...) sign in to a profile too.
    A plugin sign-in that succeeds saves its `models` to `store`. So does a GitHub Copilot sign-in, with every
    model the account serves, and `select_default` decides whether its preferred one becomes current.
    A Codex sign-in saves every model its catalog lists, or `CODEX_MODELS` when the catalog cannot be read.
    A Claude Code sign-in signs in through the `claude` executable and saves `CLAUDE_AGENT_MODELS`.
    `dialogs` asks wherever a menu was opened, such as the web UI: subscriptions wait on their waiting
    screen and API keys come from `/keys`;
    connections and plugin sign-ins, which ask in the terminal, raise `ValueError` saying so.
    Without them, where Pax has no terminal, Codex waits on `remote_dialogs`' screen and a plugin's
    handler asks there through `line_input.read_line`.
    """
    plugins = plugins or {}
    if len(args) > 1:
        raise ValueError(_login_usage(plugins))
    if args:
        name, profile = split_profile(args[0])
        name = LOGIN_ALIASES.get(name, name)
    elif (picked := await _pick_login(plugins, runners)) is None:
        return ''
    else:
        name, profile = picked, None
    if profile == ALL:
        raise ValueError(f'{name}@* means every {name} account, so it cannot be signed in to. Run /login {name}@NAME.')
    if profile == DEFAULT:
        profile = None
    plugin = plugins.get(name)
    message = await _sign_in(name, profile=profile, codex=codex, plugins=plugins, store=store, dialogs=dialogs)
    # A plugin and Claude Code keep their own tokens; skip recording or adding models after a cancelled sign-in.
    external = plugin is not None or name == claude_code.ACCOUNT
    if (
        store is not None
        and not isinstance(message, SignInCancelled)
        and (external or has_credentials(account=account(name, profile)))
    ):
        remember(store, login=name, profile=profile, plugin=plugin, external=external and plugin is None)
        message += await _add_subscription_models(
            name, store=store, codex=codex, profile=profile, select_default=select_default
        )
    return message


async def _add_subscription_models(
    name: str,
    *,
    store: SettingsStore,
    codex: 'CodexAuth',
    profile: str | None,
    select_default: Callable[[str], bool],
) -> str:
    """After a subscription sign-in that was not cancelled, save its models; the text to add to `message`."""
    if name == github_copilot.ACCOUNT:
        return ' ' + await _add_copilot_models(store, profile=profile, select_default=select_default)
    if name == CODEX:
        return ' ' + await _add_codex_models(store, codex=codex, profile=profile)
    if name == claude_code.ACCOUNT:
        return ' ' + _add_claude_code_models(store, profile=profile, select_default=select_default)
    return ''


async def _add_codex_models(store: SettingsStore, *, codex: 'CodexAuth', profile: str | None) -> str:
    """Save every model a Codex login can use, or the built-in list when its catalog cannot be read."""
    try:
        provider = await codex.hold_provider(codex.account_provider(account(CODEX, profile)))
        names = await codex_models.discover(provider)
        models = [with_profile(f'{CODEX}:{name}', profile) for name in names]
        added = f'Added {len(models)} Codex models.'
    except UserError as exc:
        from pydantic_ai_pax.models.model_catalog import CODEX_MODELS

        models = [with_profile(model, profile) for model in CODEX_MODELS]
        added = f'{exc} Added the {len(models)} built-in Codex models.'
    for model in models:
        store.add_model(name=model)
    return added


def _add_claude_code_models(store: SettingsStore, *, profile: str | None, select_default: Callable[[str], bool]) -> str:
    """Save the Claude models Claude Code runs and offer the newest Fable or Opus one to `select_default`."""
    from pydantic_ai_pax.models.model_catalog import CLAUDE_AGENT_MODELS

    models = [with_profile(model, profile) for model in CLAUDE_AGENT_MODELS]
    for model in models:
        store.add_model(name=model)
    added = f'Added {len(models)} Claude Code models.'
    preferred = claude_code.default_model(models)
    if select_default(preferred):
        return f'{added} Selected {preferred}.'
    return added


async def _add_copilot_models(
    store: SettingsStore, *, profile: str | None, select_default: Callable[[str], bool]
) -> str:
    """Save every model a Copilot login serves and offer the preferred one to `select_default`."""
    try:
        names = await github_copilot.discover(account=account(github_copilot.ACCOUNT, profile))
    except UserError as exc:
        return f'GitHub Copilot models were not added: {exc}'
    models = {name: with_profile(f'{github_copilot.ACCOUNT}:{name}', profile) for name in names}
    for model in models.values():
        store.add_model(name=model)
    added = f'Added {len(models)} GitHub Copilot models.'
    preferred = models[github_copilot.default_model(names)]
    if select_default(preferred):
        return f'{added} Selected {preferred}.'
    return added


async def _sign_in(
    name: str,
    *,
    profile: str | None,
    codex: 'CodexAuth',
    plugins: Mapping[str, PluginLogin],
    store: SettingsStore | None,
    dialogs: Dialogs | None,
) -> str:
    if name == CODEX:
        return await codex.login(
            [] if profile is None else [account(name, profile)], dialogs=dialogs or remote_dialogs()
        )
    if name == claude_code.ACCOUNT:
        # The default login is the user's own `claude`, so adding it must not switch its account.
        reuse = (
            profile is None
            and store is not None
            and not any((row.provider, row.profile) == (name, None) for row in store.accounts())
        )
        return await claude_code.login(
            console=codex.console, account=account(name, profile), dialogs=dialogs, reuse=reuse
        )
    if name == github_copilot.ACCOUNT:
        return await github_copilot.login(console=codex.console, account=account(name, profile), dialogs=dialogs)
    if (login := plugins.get(name)) is not None:
        if dialogs is not None:  # Its handler asks in the terminal, with no dialogs to ask through.
            target = account(name, profile)
            raise ValueError(f'Sign in to {target} in the terminal: /login {target}.')
        return await _plugin_login(login, profile=profile, store=store)
    from pydantic_ai_pax.models import key_profiles

    if key_profiles.supports(name, profile=profile):
        return await key_profiles.login(provider=name, profile=profile, console=codex.console, dialogs=dialogs)
    raise ValueError(_login_usage(plugins))


async def _plugin_login(login: PluginLogin, *, profile: str | None, store: SettingsStore | None) -> str:
    """Run a plugin's sign-in, for a profile when it offers them, and save its models on success."""
    if profile is None:
        message = await login.handler()
    elif login.profile_handler is None:
        raise ValueError(f'The {login.name} sign-in does not support profiles. Run /login {login.name}.')
    else:
        message = await login.profile_handler(profile)
    if store is not None and not isinstance(message, SignInCancelled):
        for model in login.models:
            store.add_model(name=with_profile(model, profile))
    return message


def _login_usage(plugins: Mapping[str, PluginLogin]) -> str:
    return f'Usage: /login [{"|".join(login_names(plugins))}][@PROFILE]'


async def _pick_login(plugins: Mapping[str, PluginLogin], runners: Runners) -> str | None:
    """Ask which sign-in to run; `None` when cancelled."""
    menu = (
        MenuBuilder('Sign in')
        .style(markdown_style())
        .items([MenuItem(name, value=name) for name in login_names(plugins)])
        .footer_hint('Enter sign in - Esc cancel')
        .key_source(menu_key)
        .build()
    )
    result = await run_worker(lambda: runners.run_list(menu))
    if result.cancelled or result.item is None or not isinstance(result.item.value, str):
        return None
    return result.item.value


def code_from_paste(*, text: str, state: str) -> str:
    """Accept the redirect URL the browser landed on, or the bare authorization code."""
    params = {name: values[0] for name, values in parse_qs(urlparse(text).query).items()}
    if 'code' not in params and 'error' not in params:
        return text
    # Compared in constant time on encoded bytes, so a non-ASCII `state` cannot raise; a pasted
    # lone surrogate (from undecodable stdin bytes) encodes under `surrogatepass` instead.
    supplied_state = params.get('state')
    if supplied_state is None or not secrets.compare_digest(
        supplied_state.encode(errors='surrogatepass'), state.encode(errors='surrogatepass')
    ):
        raise UserError('That URL belongs to a different login attempt. Run /login openai-codex again.')
    if error := params.get('error'):
        raise UserError(f'Authorization failed: {error}')
    return params['code']


class CodexCredentials(OpenAICodexCredentialSource):
    """Keep tokens out of SQLite and persist core-managed refreshes in keyring."""

    def __init__(self, *, account: str = CODEX) -> None:
        """`account` is `openai-codex` for the default profile, or `openai-codex@PROFILE`."""
        self.account = account

    async def load(self) -> OpenAICodexCredentials:
        """Load credentials without falling back to another application's tokens."""
        value = await anyio.to_thread.run_sync(partial(load_credentials, account=self.account), abandon_on_cancel=True)
        if value is None:
            if self.account != CODEX:
                raise UserError(f'Codex is not connected. Run /login {self.account}.')
            raise UserError(_NOT_CONNECTED)
        try:
            return _CREDENTIALS.validate_json(value)
        except ValidationError:
            raise UserError(f'Stored Codex credentials are invalid. Run /login {self.account}.') from None

    async def save(self, credentials: OpenAICodexCredentials) -> None:
        """Persist core's refreshed tokens, but only over a login that still exists.

        Core calls this after a refresh. Signing out deletes the login under the same lock, so a
        refresh that finishes afterwards raises here instead of signing the account back in, and core
        fails that request.
        """
        value = _CREDENTIALS.dump_json(credentials).decode()
        replaced = await anyio.to_thread.run_sync(
            partial(replace_credentials, value=value, account=self.account), abandon_on_cancel=True
        )
        if not replaced:
            raise UserError(f'{self.account} was signed out. Run /login {self.account} to use it again.')

    async def save_login(self, credentials: OpenAICodexCredentials) -> None:
        """Save a new sign-in, creating the login."""
        value = _CREDENTIALS.dump_json(credentials).decode()
        await anyio.to_thread.run_sync(
            partial(save_credentials, value=value, account=self.account), abandon_on_cancel=True
        )


class CodexAuth:
    """One session's Codex login command, over the native Codex provider cached per profile."""

    def __init__(
        self,
        console: Console,
        *,
        read_line: ReadLine | None = None,
        login_timeout: float = 300,
        providers: dict[str, OpenAICodexProvider] | None = None,
        hold: Callable[[OpenAICodexProvider], Awaitable[OpenAICodexProvider]] | None = None,
        release: Callable[[OpenAICodexProvider], Awaitable[None]] | None = None,
    ) -> None:
        """Defer all credential access until login or a Codex request; `read_line` defaults to one under `console`.

        `providers` is the cache the process's sessions share, so each account refreshes its tokens once;
        `hold` keeps one entry on each cached provider until `forget` releases it through `release` or the process closes.
        """
        self.console = console
        self.read_line = read_line or partial(line_input.read_line, console=console, hidden=True)
        self.login_timeout = login_timeout
        self.source = CodexCredentials()
        self._providers: dict[str, OpenAICodexProvider] = {} if providers is None else providers
        self._hold = hold
        self._release = release

    @property
    def provider(self) -> OpenAICodexProvider | None:
        """The default profile's provider, once a request has built it."""
        return self._providers.get(CODEX)

    async def login(self, args: list[str], *, dialogs: Dialogs | None = None) -> str:
        """Run core's authorization-code + PKCE flow with a five-minute timeout.

        `args` is empty, `['openai-codex']`, or `['openai-codex@PROFILE']` to sign in another account.
        With `dialogs`, their waiting screen shows the link and waits for the browser to come back to
        this machine, instead of the terminal opening the browser and offering to paste the URL.
        """
        provider, profile = split_profile(args[0]) if len(args) == 1 else ('', None)
        if args and (len(args) > 1 or provider != CODEX):
            raise ValueError('Usage: /login openai-codex[@PROFILE]')
        name = account(CODEX, profile)
        source = CodexCredentials(account=name)
        flow = OpenAICodexOAuthFlow()
        who = 'ChatGPT/Codex' if profile is None else f'ChatGPT/Codex for profile {profile}'
        if dialogs is not None:
            try:
                with fail_after(self.login_timeout):
                    credentials = await self._wait(flow, dialogs, who=who, name=name)
            except TimeoutError:
                raise UserError(f'Codex login timed out. Run /login {name} to try again.') from None
            if credentials is None:
                return SignInCancelled(f'{who} sign-in cancelled.')
            await source.save_login(credentials)
            await self.forget(name)
            return await anyio.to_thread.run_sync(self._connected, name, profile)
        self.console.print(
            f'Sign in to {who} in your browser. Waiting up to five minutes.', style=theme.color(theme.INFO)
        )
        url = flow.authorization_url()
        self.console.print(Text(url, style=Style(link=url)), highlight=False)
        self.console.print(
            'If the browser cannot reach this machine (for example over SSH), paste the URL it ends up on.',
            style=theme.color(theme.MUTED),
        )

        # Launching in a thread keeps the loop available for core's callback listener.
        async def launch_browser() -> None:
            await anyio.to_thread.run_sync(open_browser, url, abandon_on_cancel=True)

        browser = asyncio.create_task(launch_browser())
        try:
            with fail_after(self.login_timeout):
                credentials = await callback_or_paste(
                    flow.exchange_code_from_callback(), self._exchange_paste(flow), console=self.console
                )
            await source.save_login(credentials)
            await self.forget(name)
        except TimeoutError:
            raise UserError(f'Codex login timed out. Run /login {name} to try again.') from None
        finally:
            browser.cancel()
            await asyncio.gather(browser, return_exceptions=True)
        return await anyio.to_thread.run_sync(self._connected, name, profile)

    @staticmethod
    def _connected(name: str, profile: str | None) -> str:
        connected = 'Codex connected.' if profile is None else f'Codex connected as {name}; use {name}:MODEL.'
        return f'{connected} {storage_summary(account=name)}'

    @staticmethod
    async def _wait(
        flow: OpenAICodexOAuthFlow, dialogs: Dialogs, *, who: str, name: str
    ) -> OpenAICodexCredentials | None:
        """The browser's callback, behind `dialogs`' waiting screen; `None` when the user cancels it."""
        received: list[OpenAICodexCredentials] = []

        async def callback(show: Callable[[str], None]) -> None:
            show(f'Open this link to sign in:\n\n{flow.authorization_url()}')
            try:
                received.append(await flow.exchange_code_from_callback())
            except OSError as exc:
                raise UserError(
                    f'The local sign-in callback is unavailable ({exc}). '
                    f'Run /login {name} in the terminal to paste the URL instead.'
                ) from None

        description = (
            f'Sign in to {who} in your browser. This closes by itself once the browser comes back to '
            'this machine; from another machine, run /login in the terminal instead.'
        )
        if not await dialogs.wait(title=f'Signing in to {who}', description=description, task=callback):
            return None
        return received[0]

    async def _exchange_paste(self, flow: OpenAICodexOAuthFlow) -> OpenAICodexCredentials:
        """Prompt until something is pasted; Esc or Ctrl+C abandons the login."""
        while True:
            text = await self.read_line(_PASTE_PROMPT)
            if text is None:
                raise UserError('Codex login cancelled.')
            if text := text.strip():
                return await flow.exchange_code(code_from_paste(text=text, state=flow.state))

    async def forget(self, account: str) -> None:
        """Drop and release an account's cached providers after it signs in or out, so the next request reads its sign-in."""
        keys = [key for key in self._providers if key.partition(' ')[0] == account]
        for provider in [self._providers.pop(key) for key in keys]:
            if self._release is not None:
                await self._release(provider)

    async def hold_provider(self, provider: OpenAICodexProvider) -> OpenAICodexProvider:
        """Hold one entry on cached `provider` until it is released or the process closes, when a hold hook is wired."""
        return await self._hold(provider) if self._hold is not None else provider

    async def model(self, name: str, *, base_url: str | None = None) -> OpenAICodexModel:
        """Reuse each profile's core provider so it owns refresh and credential persistence."""
        ref = parse_model(name)
        provider = await self.hold_provider(self.account_provider(ref.account, base_url))
        return OpenAICodexModel(ref.name, provider=provider)

    def account_provider(self, account: str, base_url: str | None = None) -> OpenAICodexProvider:
        """The core provider for `openai-codex` or `openai-codex@PROFILE`, shared by models and usage checks.

        One with a `base_url` is cached as `ACCOUNT BASE_URL`, so its endpoint refreshes its tokens once too.
        """
        key = account if base_url is None else f'{account} {base_url}'
        provider = self._providers.get(key)
        if provider is None:
            source = self.source if account == CODEX else CodexCredentials(account=account)
            provider = self._providers[key] = OpenAICodexProvider(credential_source=source, base_url=base_url)
        return provider

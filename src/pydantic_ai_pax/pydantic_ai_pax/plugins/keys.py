"""A plugin settings menu's credential rows: a `/keys` entry, or a browser sign-in, never in plugin settings.

Each asks through the `Dialogs` it is given, so it works wherever the menu was opened.
Browser sign-ins go through `pydantic_ai_pax.plugins.sign_in`.
"""

import asyncio
import concurrent.futures
import warnings
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass
from functools import partial
from typing import ClassVar, TypeVar, overload

from anyio import to_thread
from pydantic import BaseModel, ValidationError
from typing_extensions import deprecated

from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UserError
from pydantic_ai_pax.config.api_keys import (
    KeyExistsError,
    KeyReference,
    forget_connection,
    load_keys,
    resolve_key,
    save_key,
    save_key_connection,
    validate_plugin_slot_name,
)
from pydantic_ai_pax.config.credential_store import PLUGIN_KEY_PREFIX, load_credentials
from pydantic_ai_pax.pkce import PKCESignIn, finish_write
from pydantic_ai_pax.plugins.menus import Action, Dialogs, Option
from pydantic_ai_pax.plugins.sign_in import wait_for_sign_in
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.menus.menu_worker import worker_stopping

__all__ = ('KeySlot', 'browser_sign_in', 'choose_key')

ResultT = TypeVar('ResultT')

_ENTER = 'enter'
"""The picker's "type a new one" choice; saved key names are upper case, so none can be this."""


class _SavedKeyRef(BaseModel):
    """The credential-store JSON shape `api_keys.key_users` expects: `{"token": {"name": "..."}}`."""

    token: KeyReference
    setup: str | None = None


_Check = Callable[[str], str | None]
"""Why a key value would be rejected, or `None` when it is fine, as `Dialogs.text`'s `check` says."""


@dataclass(frozen=True, init=False, kw_only=True)
class KeySlot:
    """One plugin's named `/keys` reference in the credential store, never the secret itself.

    Stores `{"token": {"name": "..."}}` under a dedicated `plugin-key-<account>` account in the
    credential store (isolated from provider logins and built-in slots), so `/keys` discovers it,
    refuses to rename a key while the plugin uses it, and surfaces `setup` in save and rename errors.
    """

    account: str
    default_name: str
    service: str
    setup: str
    _builtin: ClassVar[bool] = False

    @overload
    def __init__(self, /, *, account: str, default_name: str, service: str, setup: str) -> None: ...

    # TODO(1.0): remove, leaving every field keyword-only.
    @overload
    @deprecated('Pass `account` to `KeySlot` by keyword.', category=PydanticAIDeprecationWarning)
    def __init__(self, positional: str, /, *, default_name: str, service: str, setup: str) -> None: ...

    def __init__(
        self, positional: str | None = None, /, *, account: str = '', default_name: str, service: str, setup: str
    ) -> None:
        if positional is not None:
            if account:
                raise TypeError("KeySlot() got multiple values for argument 'account'")
            warnings.warn('Pass `account` to `KeySlot` by keyword.', PydanticAIDeprecationWarning, stacklevel=2)
            account = positional
        for name, value in (
            ('account', account),
            ('default_name', default_name),
            ('service', service),
            ('setup', setup),
        ):
            object.__setattr__(self, name, value)
        self.__post_init__()

    def __post_init__(self) -> None:
        # Also run by the generated `__init__` of a `@dataclass` subclass.
        validate_plugin_slot_name(self.account)

    @property
    def storage_account(self) -> str:
        """The credential-store account holding this slot's reference."""
        return self.account if self._builtin else f'{PLUGIN_KEY_PREFIX}{self.account}'

    def load(self) -> KeyReference | None:
        """The saved `/keys` reference, or `None` when none has been chosen. Blocking."""
        raw = load_credentials(account=self.storage_account)
        if raw is None:
            return None
        try:
            return _SavedKeyRef.model_validate_json(raw).token
        except ValidationError:
            raise UserError(f'The saved {self.service} key choice is invalid. {self.setup}') from None

    def resolve(self) -> str | None:
        """Resolve the saved key's current value, or `None` when no key is chosen.

        Fails closed with `UserError` when the referenced key was deleted from `/keys`. Blocking.
        """
        reference = self.load()
        if reference is None:
            return None
        return resolve_key(token=reference)

    def save(self, ref: KeyReference) -> None:
        """Remember `ref` in the credential store under the `/keys` lock so it cannot race a rename. Blocking."""
        setup = None if self._builtin else self.setup
        payload = _SavedKeyRef(token=ref, setup=setup).model_dump_json(exclude_none=True)
        save_key_connection(account=self.storage_account, token=ref, value=payload, setup=setup)

    def clear(self) -> None:
        """Forget the saved key reference; the key itself stays in `/keys`. Blocking."""
        forget_connection(account=self.storage_account)

    async def choose(
        self,
        dialogs: Dialogs,
        *,
        label: str | None = None,
        check: Callable[[str], str | None] | None = None,
    ) -> KeyReference | None:
        """Pick a saved key or enter a new masked one, save the reference, and return it; `None` means cancelled."""
        prompt_label = label or f'{self.service} API key (saved in /keys as {self.default_name})'
        reference = await choose_key(name=self.default_name, label=prompt_label, dialogs=dialogs, check=check)
        if reference is None:
            return None
        await finish_write(asyncio.to_thread(self.save, reference))
        return reference

    def pick_action(
        self,
        *,
        label: str,
        chosen: Callable[[KeyReference], str],
        unchanged: Sequence[str] = (),
        check: Callable[[str], str | None] | None = None,
    ) -> Action:
        """A settings menu action running `choose`: `[chosen(reference)]`, `unchanged` when cancelled, or the error."""

        async def pick(dialogs: Dialogs) -> list[str]:
            try:
                reference = await self.choose(dialogs, label=label, check=check)
            except (ValueError, UserError) as exc:  # Rejected by `check`, or deleted from `/keys` since it was picked.
                return [str(exc)]
            return list(unchanged) if reference is None else [chosen(reference)]

        return pick

    def display(self, *, unset: str, invalid: str = '(invalid; choose again)') -> str:
        """The chosen key's name for a settings menu row, `unset` when none is chosen, `invalid` when unreadable. Blocking."""
        try:
            reference = self.load()
        except UserError:
            return invalid
        return unset if reference is None else reference.name

    def note(self, *, unset: str = '') -> str:
        """Short status note for a settings menu `FieldRow`: `unset` when none chosen, empty when present in `/keys`. Blocking."""
        try:
            reference = self.load()
        except UserError:
            return 'invalid; choose again'
        if reference is None:
            return unset
        try:
            keys = load_keys()
        except UserError:
            return '/keys is unreadable'
        return '' if reference.name in keys else 'missing from /keys'


async def choose_key(
    *, name: str, label: str, dialogs: Dialogs, check: Callable[[str], str | None] | None = None
) -> KeyReference | None:
    """Pick a saved key, or save a new masked value under `name`; `None` means cancelled.

    `check` says why a value would be rejected: a typed one is checked as it is typed, on every edit, so keep it
    cheap and synchronous; a picked one that fails raises `ValueError` with that reason. Replacing an existing
    `name` asks first, because every plugin and connection naming that key would change with it.
    """
    problem = None if check is None else partial(_problem, check)
    # The key's name, not `label`: a caller's label can hold free text, such as the reason a model gave.
    with telemetry.span('key prompt', key_name=name) as span:
        choice = await _ask(name=name, label=label, dialogs=dialogs, check=problem)
        span.set('answer', _answer(choice))
    if not choice:
        return None
    keys = await to_thread.run_sync(load_keys, abandon_on_cancel=True)
    if isinstance(choice, KeyReference):
        # Deleted since the picker opened: saving the reference reports it.
        if problem is not None and choice.name in keys and (reason := problem(keys[choice.name].get_secret_value())):
            raise ValueError(reason)
        return choice
    # A `Dialogs` that ignores `check`, such as a plugin's own, would otherwise let it through.
    if problem is not None and (reason := problem(choice)):
        raise ValueError(reason)
    replace = name in keys
    while True:
        if replace and not await dialogs.confirm(
            title=f'{name} is already in /keys',
            yes=f'Replace {name} for every plugin and connection that uses it',
            no='Keep the saved token',
        ):
            return None
        try:
            await finish_write(asyncio.to_thread(partial(save_key, name=name, value=choice, replace=replace)))
        except KeyExistsError:  # Another session saved `name` since `keys` was read: ask before replacing it.
            replace = True
        else:
            return KeyReference(name=name)


# TODO(1.0): call `check` directly once a raising one is no longer accepted.
def _problem(check: _Check, value: str) -> str | None:
    try:
        return check(value)
    except ValueError as exc:
        # Named, since the warning's location is inside Pax, at a depth that depends on the dialog.
        warnings.warn(
            f'Key check `{getattr(check, "__qualname__", check)}` raises `ValueError`, which is deprecated; '
            'return the problem instead.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
        return str(exc) or 'This value is not accepted.'


async def _ask(*, name: str, label: str, dialogs: Dialogs, check: _Check | None) -> KeyReference | str | None:
    """A saved key's name, or a typed value; straight to typing when `/keys` is empty. The picker shows only names."""
    keys = await to_thread.run_sync(load_keys, abandon_on_cancel=True)
    if keys:
        picked = await dialogs.choose(
            title=label,
            options=[
                *(Option(value=saved, label=saved) for saved in sorted(keys)),
                Option(value=_ENTER, label='Enter a different API key'),
            ],
            description='Choose a saved key for this connection. Only key names are displayed.',
        )
        if picked is None:
            return None
        if picked != _ENTER:
            return KeyReference(name=picked)
    return await dialogs.text(
        title=label,
        label='Token',
        placeholder=f'Paste the token; it is saved in /keys as {name}',
        secret=True,
        check=check,
    )


def _answer(choice: KeyReference | str | None) -> str:
    """What kind of answer the key prompt got; never the key's value."""
    if choice is None:
        return 'cancelled'
    if isinstance(choice, KeyReference):
        return 'saved key'
    return 'typed' if choice else 'no key'


async def browser_sign_in(session: PKCESignIn, dialogs: Dialogs) -> bool:
    """Sign in through the browser behind a waiting screen showing the URL; whether it finished (backing out cancels).

    The screen closes by itself when the callback arrives.
    Sign-in errors, such as a denial in the browser or a timeout, propagate as `UserError`.
    """
    return await wait_for_sign_in(_ShowsLink(session), dialogs=dialogs)


class _ShowsLink:
    """A `PKCESignIn` for the waiting screen, always showing its link, not only when no browser opens."""

    def __init__(self, session: PKCESignIn) -> None:
        self.session = session
        self.service = session.service

    async def sign_in(self, *, show: Callable[[str], object]) -> None:
        flow = self.session.start()
        minutes = round(self.session.timeout / 60)
        show(f'Waiting up to {minutes} minutes. If no browser opened, open this URL:\n\n{flow.authorization_url()}')
        await self.session.sign_in(flow, show=lambda url: None)


def on_loop(
    operation: Callable[[], Coroutine[object, object, ResultT]], loop: asyncio.AbstractEventLoop
) -> ResultT | None:
    """Run an async flow from a menu worker thread; `None` when the worker is told to stop first.

    The flow's own widgets watch their own stop signal, so a stopping worker must cancel it explicitly, then wait
    for it to wind down.
    """
    running = asyncio.run_coroutine_threadsafe(operation(), loop)
    # Poll with `wait`, not `result(timeout=)`: its `TimeoutError` is the builtin, which the flow may raise too.
    while not concurrent.futures.wait([running], timeout=0.05).done:
        if worker_stopping():
            running.cancel()
            concurrent.futures.wait([running])  # A started `/keys` write finishes before the menu is released.
            return None
    return running.result()

"""A plugin settings menu's credential rows: a `/keys` entry, or a browser sign-in, never in plugin settings.

Each asks through the `Dialogs` it is given, so it works wherever the menu was opened.
Browser sign-ins go through `pydantic_ai_pax.plugins.sign_in`.
"""

import asyncio
import concurrent.futures
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from functools import partial
from typing import ClassVar, Literal, TypeVar

from anyio import to_thread
from pydantic import ValidationError

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config.api_keys import (
    KeyExistsError,
    KeyReference,
    SavedKeyRef,
    forget_connection,
    load_keys,
    resolve_key,
    save_key,
    save_key_connection,
    validate_plugin_slot_name,
)
from pydantic_ai_pax.config.credential_store import PLUGIN_KEY_PREFIX, load_credentials
from pydantic_ai_pax.pkce import PKCESignIn, finish_write
from pydantic_ai_pax.plugins.menus import Dialogs, Option
from pydantic_ai_pax.plugins.sign_in import wait_for_sign_in
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.menus.menu_worker import worker_stopping

__all__ = ('KeySlot', 'browser_sign_in', 'choose_key')

ResultT = TypeVar('ResultT')

_ENTER = 'enter'
_NONE = 'none'
"""The picker's "type a new one" and "no key" choices; saved key names are upper case, so none can be these."""


@dataclass(frozen=True)
class KeySlot:
    """One plugin's named `/keys` reference in the credential store, never the secret itself.

    Stores `{"token": {"name": "..."}}` under a dedicated `plugin-key-<account>` account in the
    credential store (isolated from provider logins and built-in slots), so `/keys` discovers it,
    refuses to rename a key while the plugin uses it, and surfaces `setup` in save and rename errors.
    """

    account: str
    default_name: str = field(kw_only=True)
    service: str = field(kw_only=True)
    setup: str = field(kw_only=True)
    _builtin: ClassVar[bool] = False

    def __post_init__(self) -> None:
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
            return SavedKeyRef.model_validate_json(raw).token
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
        payload = SavedKeyRef(token=ref, setup=setup).model_dump_json(exclude_none=True)
        save_key_connection(account=self.storage_account, token=ref, value=payload, setup=setup)

    def clear(self) -> None:
        """Forget the saved key reference; the key itself stays in `/keys`. Blocking."""
        forget_connection(account=self.storage_account)

    async def choose(
        self,
        dialogs: Dialogs,
        *,
        label: str | None = None,
        check: Callable[[str], None] = lambda value: None,
    ) -> KeyReference | None:
        """Pick a saved key or enter a new masked one, save the reference, and return it; `None` means cancelled."""
        prompt_label = label or f'{self.service} API key (saved in /keys as {self.default_name})'
        reference = await choose_key(name=self.default_name, label=prompt_label, dialogs=dialogs, check=check)
        if reference is None:
            return None
        await finish_write(asyncio.to_thread(self.save, reference))
        return reference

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
    *, name: str, label: str, dialogs: Dialogs, check: Callable[[str], None] = lambda value: None
) -> KeyReference | None:
    """Pick a saved key, or save a new masked value under `name`; `None` means cancelled.

    `check` raises `ValueError` for a value the service would reject, whether picked or typed. Replacing an
    existing `name` asks first, because every plugin and connection naming that key would change with it.
    """
    return await pick_key(name=name, label=label, dialogs=dialogs, check=check) or None


async def pick_key(
    *,
    name: str,
    label: str,
    dialogs: Dialogs,
    check: Callable[[str], None] = lambda value: None,
    optional: bool = False,
) -> KeyReference | Literal[''] | None:
    """`choose_key`, also offering no key when `optional`; `''` is that answer, or an empty typed value."""
    # The key's name, not `label`: a caller's label can hold free text, such as the reason a model gave.
    with telemetry.span('key prompt', key_name=name) as span:
        placeholder = f'Paste the token; it is saved in /keys as {name}'
        choice = await ask_key(label=label, dialogs=dialogs, placeholder=placeholder, optional=optional)
        span.set('answer', answer_kind(choice))
    if not choice:
        return None if choice is None else ''
    keys = await to_thread.run_sync(load_keys, abandon_on_cancel=True)
    if isinstance(choice, KeyReference):
        if choice.name in keys:  # Deleted since the picker opened: saving the reference reports it.
            check(keys[choice.name].get_secret_value())
        return choice
    check(choice)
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


async def ask_key(
    *, label: str, dialogs: Dialogs, placeholder: str = '', optional: bool = False
) -> KeyReference | str | None:
    """A saved key's name, a typed value, or `''` for "No API key" when `optional`; nothing is saved.

    The picker shows only names, and goes straight to typing when `/keys` is empty.
    """
    keys = await to_thread.run_sync(load_keys, abandon_on_cancel=True)
    if keys:
        picked = await dialogs.choose(
            title=label,
            options=[
                *(Option(value=saved, label=saved) for saved in sorted(keys)),
                Option(value=_ENTER, label='Enter a different API key'),
                *([Option(value=_NONE, label='No API key')] if optional else []),
            ],
            description='Choose a saved key for this connection. Only key names are displayed.',
        )
        if picked is None:
            return None
        if picked == _NONE:
            return ''
        if picked != _ENTER:
            return KeyReference(name=picked)
    return await dialogs.text(title=label, label='Token', placeholder=placeholder, secret=True)


def answer_kind(choice: KeyReference | str | None) -> str:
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
    return await wait_for_sign_in(_ShowsLink(session), dialogs)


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

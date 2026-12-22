"""The `/keys` picker behind `choose_key`, for Pax's own connection prompts: names only, never values."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from anyio import to_thread
from pydantic import SecretStr

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config.api_keys import KeyExistsError, KeyReference, load_keys, save_key
from pydantic_ai_pax.pkce import finish_write
from pydantic_ai_pax.plugins.menus import Dialogs, Option
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.menus.dialogs import preview_width, wrap

_ENTER = 'enter'
_NONE = 'none'
"""The picker's "type a new one" and "no key" choices; saved key names are upper case, so none can be these."""


class SavedMeanwhileError(UserError):
    """Another session saved a typed key's name in `/keys` after the user was asked about replacing it."""


@dataclass(frozen=True)
class TypedKey:
    """A typed key that is not in `/keys` yet; `save` puts it there under `name`."""

    name: str
    value: SecretStr
    replace: bool
    """Whether the user agreed to replace a key already saved as `name`."""

    def save(self) -> KeyReference:
        """Save it, failing with `SavedMeanwhileError` if another session saved `name` since the user was asked. Blocking."""
        try:
            save_key(name=self.name, value=self.value.get_secret_value(), replace=self.replace)
        except KeyExistsError:
            raise SavedMeanwhileError(
                f'Another session saved {self.name} in /keys meanwhile. Connect again to choose.'
            ) from None
        return KeyReference(name=self.name)


async def ask_new_key(
    *,
    name: str,
    label: str,
    dialogs: Dialogs,
    check: Callable[[str], None] = lambda value: None,
    optional: bool = False,
) -> KeyReference | TypedKey | Literal[''] | None:
    """A saved key, or a typed one to save as `name` later; `''` is "No API key" or an empty typed value.

    Replacing a saved `name` is confirmed here, but nothing is saved, so a caller can save only once the key has
    worked. `check` runs in a worker thread: it may build a provider, which can read files or import an SDK.
    """
    # The key's name, not `label`: a caller's label can hold free text, such as the reason a model gave.
    with telemetry.span('key prompt', key_name=name) as span:
        placeholder = f'Paste the token; it is saved in /keys as {name}'
        if optional:
            placeholder += ', or leave it empty for no key'
        choice = await ask_key(label=label, dialogs=dialogs, placeholder=placeholder, optional=optional, saved_as=name)
        span.set('answer', answer_kind(choice))
    if not choice:
        return None if choice is None else ''
    keys = await to_thread.run_sync(load_keys, abandon_on_cancel=True)
    if isinstance(choice, KeyReference):
        if choice.name in keys:  # Deleted since the picker opened: saving the reference reports it.
            await to_thread.run_sync(check, keys[choice.name].get_secret_value(), abandon_on_cancel=True)
        return choice
    await to_thread.run_sync(check, choice, abandon_on_cancel=True)
    exists = name in keys
    if exists and not await _replace(name, dialogs):
        return None
    return TypedKey(name=name, value=SecretStr(choice), replace=exists)


async def pick_key(
    *,
    name: str,
    label: str,
    dialogs: Dialogs,
    check: Callable[[str], None] = lambda value: None,
    optional: bool = False,
) -> KeyReference | Literal[''] | None:
    """`ask_new_key`, saving a typed key in `/keys` at once."""
    key = await ask_new_key(name=name, label=label, dialogs=dialogs, check=check, optional=optional)
    while isinstance(key, TypedKey):
        try:
            await finish_write(asyncio.to_thread(key.save))
        except SavedMeanwhileError:  # Another session saved `name` since `keys` was read: ask before replacing it.
            if not await _replace(name, dialogs):
                return None
            key = replace(key, replace=True)
        else:
            return KeyReference(name=name)
    return key


async def _replace(name: str, dialogs: Dialogs) -> bool:
    return await dialogs.confirm(
        title=f'{name} is already in /keys',
        yes=f'Replace {name} for every plugin and connection that uses it',
        no='Cancel, keeping the saved token',
    )


async def ask_key(
    *, label: str, dialogs: Dialogs, placeholder: str = '', optional: bool = False, saved_as: str = ''
) -> KeyReference | str | None:
    """A saved key's name, a typed value, or `''` for "No API key" when `optional`; nothing is saved.

    The picker shows only names. A required key goes straight to typing when `/keys` is empty.
    `saved_as` is the name the caller saves a typed key under, if it does.
    """
    keys = await to_thread.run_sync(load_keys, abandon_on_cancel=True)
    if keys or optional:
        if keys:
            description = 'Choose a saved key for this connection. Only key names are displayed.'
        else:
            description = '/keys is empty.'
            if saved_as:
                description += f' A key entered here is saved there for reuse, as {saved_as}.'
            description = '\n'.join(wrap(description, preview_width()))
        picked = await dialogs.choose(
            title=label,
            options=[
                *(Option(value=saved, label=saved) for saved in sorted(keys)),
                Option(value=_ENTER, label='Enter a different API key' if keys else 'Enter an API key'),
                *([Option(value=_NONE, label='No API key')] if optional else []),
            ],
            description=description,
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

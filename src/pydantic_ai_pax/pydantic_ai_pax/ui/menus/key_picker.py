"""The `/keys` picker behind `choose_key`, for Pax's own connection prompts: names only, never values."""

import asyncio
from collections.abc import Callable
from functools import partial
from typing import Literal

from anyio import to_thread

from pydantic_ai_pax.config.api_keys import KeyExistsError, KeyReference, load_keys, save_key
from pydantic_ai_pax.pkce import finish_write
from pydantic_ai_pax.plugins.menus import Dialogs, Option
from pydantic_ai_pax.ui import telemetry

_ENTER = 'enter'
_NONE = 'none'
"""The picker's "type a new one" and "no key" choices; saved key names are upper case, so none can be these."""


async def pick_key(
    *,
    name: str,
    label: str,
    dialogs: Dialogs,
    check: Callable[[str], None] = lambda value: None,
    optional: bool = False,
) -> KeyReference | Literal[''] | None:
    """`choose_key`, also offering no key when `optional`; `''` is that answer, or an empty typed value.

    `check` runs in a worker thread: it may build a provider, which can read files or import an SDK.
    """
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
            await to_thread.run_sync(check, keys[choice.name].get_secret_value(), abandon_on_cancel=True)
        return choice
    await to_thread.run_sync(check, choice, abandon_on_cancel=True)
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

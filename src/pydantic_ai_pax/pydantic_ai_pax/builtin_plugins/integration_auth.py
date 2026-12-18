"""The `auth` settings field the built-in integrations share, and reading the shapes older builds saved."""

from collections.abc import Mapping
from typing import cast

AUTH_FEATURE = 'integration-auth'
"""Tags the shared `auth` field in `Plugin.requires`, so builds from before it drop a saved `auth` for its default."""


def older_auth(data: object, *, field: str = 'auth', values: Mapping[object, str], key: str | None = None) -> object:
    """For a settings model's `mode='before'` validator: read the sign-in choice an older build saved as `auth`.

    Older builds saved it under `field`, as one of `values`' keys or, with `key`, as the key reference that field now
    holds; when `field` is `auth`, only those older values are mapped. Plugins whose older builds read a renamed
    `field` also save it beside `auth` with the same value, so the two differ only after an older build changed
    `field`: that later choice wins. Plugins whose older builds read `auth` itself save its older values.
    """
    if not isinstance(data, dict):  # pragma: no cover -- settings are always JSON objects; Pydantic rejects the rest.
        return data
    saved = dict(cast(dict[str, object], data))
    if field in saved:
        value = saved.pop(field)
        if key is not None and not isinstance(value, str | None):
            saved |= {'auth': 'key', key: value}
        else:
            saved['auth'] = next((new for old, new in values.items() if old == value), value)
    return saved

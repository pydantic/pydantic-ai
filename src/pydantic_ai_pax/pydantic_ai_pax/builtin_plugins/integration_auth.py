"""The `auth` settings field the built-in integrations share, and reading the shapes older builds saved."""

from collections.abc import Mapping
from typing import cast

AUTH_FEATURE = 'integration-auth'
"""Tags the shared `auth` field in `Plugin.requires`, so builds from before it drop a saved `auth` for its default."""


def older_auth(data: object, *, field: str = 'auth', values: Mapping[object, str], key: str | None = None) -> object:
    """For a settings model's `mode='before'` validator: read the sign-in choice an older build saved as `auth`.

    Older builds saved it under `field`, as one of `values`' keys or, with `key`, as the key reference that field now
    holds. A renamed `field` is never written by this build, so one saved beside `auth` is an older build's later
    choice and wins; when `field` is `auth`, only its older values are mapped. The next save writes the current shape.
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

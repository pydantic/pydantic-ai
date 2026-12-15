"""Built-in plugins' legacy `/keys` credential-store slots."""

from pydantic_ai_pax.plugins.keys import KeySlot


class _BuiltinKeySlot(KeySlot):
    """A built-in plugin's legacy credential-store slot registered in `api_keys._KEY_CONSUMERS`."""

    _builtin = True


def builtin_key_slot(account: str, *, default_name: str, service: str, setup: str) -> KeySlot:
    """Build a `KeySlot` backed by a built-in plugin's existing credential-store account."""
    return _BuiltinKeySlot(account=account, default_name=default_name, service=service, setup=setup)

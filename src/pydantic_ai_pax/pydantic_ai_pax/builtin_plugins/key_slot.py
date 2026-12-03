"""Built-in plugins' legacy `/keys` credential-store slots."""

from dataclasses import dataclass

from pydantic_ai_pax.plugins.keys import KeySlot


@dataclass(frozen=True)
class _BuiltinKeySlot(KeySlot):
    """A built-in plugin's legacy credential-store slot registered in `api_keys._KEY_CONSUMERS`."""

    @property
    def storage_account(self) -> str:
        return self.account


def builtin_key_slot(account: str, *, default_name: str, service: str, setup: str) -> KeySlot:
    """Build a `KeySlot` backed by a built-in plugin's existing credential-store account."""
    return _BuiltinKeySlot(account, default_name=default_name, service=service, setup=setup)

"""Signers that let a server check, later, what it issued into history a client holds.

A [UI adapter](../ui/overview.md#signing-client-held-approvals) given a
[`history_signer`][pydantic_ai.ui.UIAdapter.history_signer] uses one to sign each approval request it sends
the client, and to check the ticket a client sends back with its answer.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
from abc import ABC, abstractmethod
from collections.abc import Mapping

from .exceptions import UserError

__all__ = ('HistorySigner', 'HMACHistorySigner')


class HistorySigner(ABC):
    """Signs payloads into tokens a client holds, and checks the tokens it sends back.

    Implement it to sign with public-key signatures, for example. `sign` and `verify` are called on the
    event loop, so they have to be fast and local: load the key when the app starts, rather than calling a
    service for each token. Pydantic AI ships
    [`HMACHistorySigner`][pydantic_ai.history_signing.HMACHistorySigner].
    """

    @abstractmethod
    def sign(self, payload: bytes, *, context: bytes) -> str:
        """Sign `payload` into a token that carries it.

        Args:
            payload: The bytes to sign. The token carries them, so the client can read them.
            context: Bytes the signature covers that the token doesn't carry, such as the user a ticket
                is for. A token only verifies under the same `context`.

        Returns:
            A token that holds the payload and its signature, made of URL-safe characters.
        """
        raise NotImplementedError

    @abstractmethod
    def verify(self, token: str, *, context: bytes) -> bytes | None:
        """Check a token [`sign`][pydantic_ai.history_signing.HistorySigner.sign] made, and return its payload.

        Args:
            token: The token, as the client sent it back.
            context: The `context` the token has to have been signed with.

        Returns:
            The signed payload, or `None` if the token is malformed, was signed with a key this signer
            no longer has, or was signed for another `context`.
        """
        raise NotImplementedError


class HMACHistorySigner(HistorySigner):
    """A [`HistorySigner`][pydantic_ai.history_signing.HistorySigner] that signs with HMAC-SHA256.

    ```python
    import os

    from pydantic_ai.history_signing import HMACHistorySigner

    # Each is 32 random bytes in hex, such as from `secrets.token_hex(32)`.
    new_key = bytes.fromhex(os.environ['HISTORY_SIGNING_KEY'])
    old_key = bytes.fromhex(os.environ['OLD_HISTORY_SIGNING_KEY'])
    signer = HMACHistorySigner(keys={'2026-11': new_key, '2026-05': old_key})
    ```

    The first key signs and every key verifies, so a key is rotated in two deploys: put a new key first,
    then, once tokens signed with the old one have expired, drop it. Each token names the key it was
    signed with by its id, so the ids should not be secret.

    A token is the URL-safe base64 of a version byte, the key id, the payload and the HMAC, without
    padding. The HMAC also covers the `context`, which the token doesn't carry.
    """

    _VERSION = 1
    _MAC_SIZE = hashlib.sha256().digest_size

    def __init__(self, keys: Mapping[str, bytes]) -> None:
        """Create a signer from its keys.

        Args:
            keys: Secret keys by key id, in order: the first one signs, and all of them verify. Each key
                needs at least 32 random bytes, such as from `secrets.token_bytes(32)`, and each key id
                at most 255 bytes of UTF-8.
        """
        if not keys:
            raise UserError('`HMACHistorySigner` needs at least one key.')
        self._keys: dict[bytes, bytes] = {}
        for key_id, key in keys.items():
            encoded_id = key_id.encode()
            if not 0 < len(encoded_id) < 256:
                raise UserError(f'Key id {key_id!r} must be between 1 and 255 bytes of UTF-8.')
            if len(key) < 32:
                raise UserError(
                    f'Key {key_id!r} has {len(key)} bytes; use at least 32 random bytes, '
                    'such as from `secrets.token_bytes(32)`.'
                )
            self._keys[encoded_id] = key
        self._signing_key_id = next(iter(self._keys))

    def sign(self, payload: bytes, *, context: bytes) -> str:
        key_id = self._signing_key_id
        body = bytes([self._VERSION, len(key_id)]) + key_id + payload
        mac = self._mac(self._keys[key_id], body, context)
        return base64.urlsafe_b64encode(body + mac).rstrip(b'=').decode()

    def verify(self, token: str, *, context: bytes) -> bytes | None:
        try:
            raw = base64.urlsafe_b64decode(token + '=' * (-len(token) % 4))
        except (binascii.Error, ValueError):
            return None
        if len(raw) < 2 + self._MAC_SIZE or raw[0] != self._VERSION:
            return None
        body, mac = raw[: -self._MAC_SIZE], raw[-self._MAC_SIZE :]
        key_id_end = 2 + raw[1]
        if len(body) < key_id_end or (key := self._keys.get(body[2:key_id_end])) is None:
            return None
        if not hmac.compare_digest(mac, self._mac(key, body, context)):
            return None
        return body[key_id_end:]

    @staticmethod
    def _mac(key: bytes, body: bytes, context: bytes) -> bytes:
        return hmac.new(key, len(context).to_bytes(4, 'big') + context + body, hashlib.sha256).digest()

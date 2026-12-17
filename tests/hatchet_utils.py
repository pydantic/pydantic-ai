"""The embedded Hatchet engine release `tests/durable_exec/test_hatchet.py` runs against.

CI imports these to download the engine before the tests start, and hashes this file to key the cache that holds it.
"""

EMBEDDED_ENGINE_VERSION = 'v0.114.2'
"""Pinned so CI doesn't pick up a new release on its own.

Pinning also skips the SDK's lookup of the latest release, which leaks the redirect response it reads
(`ResourceWarning: Implicitly cleaning up <HTTPError 302: 'Found'>` on Python 3.14+).
"""

EMBEDDED_ENGINE_CHECKSUMS = {
    'hatchet-embedded-sidecar_darwin_amd64': 'b166399c59bfa94840b4ea655399dc32502ca0a1afc0cd46ffe059e3f3a429d1',
    'hatchet-embedded-sidecar_darwin_arm64': '941348bc574aaf3015866f7302caca98c34bee94073a947d494df65380699187',
    'hatchet-embedded-sidecar_linux_amd64': '5a76532c538c68cec7c8cea90240a2e56946511d2eddb840b479aa77100bef9a',
    'hatchet-embedded-sidecar_linux_arm64': '834ef280add2e049b4548655814889263621d091b5be2cbba4999dfcaa581f86',
}
"""The release's `checksums.txt`, to update with `EMBEDDED_ENGINE_VERSION`.

With a checksum, the SDK starts a downloaded engine without asking GitHub for `checksums.txt`.
"""

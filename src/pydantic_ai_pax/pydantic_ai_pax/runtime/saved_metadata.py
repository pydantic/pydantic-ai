"""Read message metadata that histories saved before the `pax_` key names carry under `clai2_` ones."""

from collections.abc import Mapping
from typing import Any


def saved_metadata(metadata: Mapping[str, Any] | None, key: str) -> Any:
    """`metadata[key]`, else the value under its former `clai2_` name, else `None`."""
    if not metadata:
        return None
    return metadata[key] if key in metadata else metadata.get(key.replace('pax_', 'clai2_', 1))

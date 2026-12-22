"""Read message metadata that histories saved before the `pax_` key names carry under their `clai2_` ones."""

from collections.abc import Mapping


def saved_metadata(metadata: Mapping[str, object] | None, key: str, former: str) -> object:
    """`metadata[key]`, else the value under its `former` name, else `None`."""
    if not metadata:
        return None
    return metadata[key] if key in metadata else metadata.get(former)

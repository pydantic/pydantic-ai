"""Internal helpers that work out the authority of workspace paths."""

from __future__ import annotations as _annotations

import unicodedata
import warnings
from collections.abc import Iterable, Mapping
from typing import TypeAlias

from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority

AUTHORITY_RANK: dict[Authority, int] = {'none': 0, 'user': 1, 'operator': 2}

AuthorityLayer: TypeAlias = tuple[Authority, Mapping[str, Authority]]
"""One wrapper's authority: its level for the workspace's files, and the levels it gives paths, keyed by path."""


def lowest_authority(levels: Iterable[Authority]) -> Authority:
    """The lowest of `levels`; `'operator'`, the highest, when there are none."""
    lowest: Authority = 'operator'
    for level in levels:
        if AUTHORITY_RANK[level] < AUTHORITY_RANK[lowest]:
            lowest = level
    return lowest


def merge_path_authority(paths: Iterable[tuple[str, Authority]]) -> dict[str, Authority]:
    """Map each path to its level, keeping the lowest for a path given more than once."""
    merged: dict[str, Authority] = {}
    for path, level in paths:
        merged[path] = lowest_authority((level, merged.get(path, level)))
    return merged


def authority_layer(authority: Authority | Mapping[str, Authority]) -> AuthorityLayer:
    """`authority` as one wrapper's layer: the level `'.'` gives, and every other path's.

    A plain level is `{'.': level}`, and a mapping without `'.'` leaves it at `'operator'`.
    """
    if isinstance(authority, str):
        return authority, {}
    paths = dict(authority)
    return paths.pop('.', 'operator'), paths


def with_path_authority(
    authority: Authority | Mapping[str, Authority],
    path_authority: Mapping[str, Authority] | None,
    *,
    owner: str,
    stacklevel: int,
) -> Authority | dict[str, Authority]:
    """`authority` with the deprecated `path_authority` of `owner` merged in as one mapping, warning if it's passed.

    Every key of `path_authority` keeps its level, and `authority` becomes `'.'`. A `'.'` key in `path_authority` was an
    ordinary path, the working directory, so it becomes `'./'`, which names the same directory without being the special
    `'.'` key: `authority` stays the level of the paths no entry covers, as before. Raises `UserError` when `authority`
    is a mapping already. `stacklevel` counts from the caller of this function, as `warnings.warn` does.
    """
    if path_authority is None:
        return authority if isinstance(authority, str) else dict(authority)
    if not isinstance(authority, str):
        raise UserError(
            f'Pass one `authority` mapping to `{owner}`, not both an `authority` mapping and the deprecated '
            '`path_authority`.'
        )
    # TODO(v3): remove `path_authority`.
    warnings.warn(
        f'`{owner}(path_authority=...)` is deprecated and will be removed in v3; pass one `authority` mapping: '
        f"`authority={{'.': {authority!r}, **path_authority}}`.",
        PydanticAIDeprecationWarning,
        stacklevel=stacklevel + 1,
    )
    paths: list[tuple[str, Authority]] = [
        ('./' if path == '.' else path, level) for path, level in path_authority.items()
    ]
    return merge_path_authority([('.', authority), *paths])


def is_within(path: str, directory: str, *, sep: str = '/') -> bool:
    return path == directory or path.startswith(directory.rstrip(sep) + sep)


def is_within_any_spelling(path: str, directory: str, *, sep: str = '/') -> bool:
    """Whether `path` is `directory` or in it, as written or ignoring case and Unicode normalization.

    Only for checks where matching more paths can lower a level, never raise one.
    """
    return is_within(path, directory, sep=sep) or is_within(
        _normalize_caseless(path), _normalize_caseless(directory), sep=sep
    )


def longest_match(
    location: str, path_authority: Mapping[str, Authority], default: Authority, *, sep: str = '/'
) -> Authority:
    matches = [path for path in path_authority if is_within(location, path, sep=sep)]
    return path_authority[max(matches, key=len)] if matches else default


def layer_authority(location: str, layer: AuthorityLayer, *, sep: str = '/') -> Authority:
    """The level one wrapper gives a location: its longest matching path's, else its own.

    Paths also match case-folded, and case-folded after Unicode normalization, keeping the lowest level, so on a
    filesystem that ignores case or normalization (macOS by default) another spelling of a lower path can't escape
    it. On one that tells them apart, this can only lower a level, never raise one.
    """
    level, path_authority = layer
    folded = merge_path_authority((path.casefold(), path_level) for path, path_level in path_authority.items())
    normalized = merge_path_authority(
        (_normalize_caseless(path), path_level) for path, path_level in path_authority.items()
    )
    return lowest_authority(
        (
            longest_match(location, path_authority, level, sep=sep),
            longest_match(location.casefold(), folded, level, sep=sep),
            longest_match(_normalize_caseless(location), normalized, level, sep=sep),
        )
    )


def _normalize_caseless(path: str) -> str:
    """`path` case-folded and in Unicode NFD, so an NFC and an NFD spelling of a name compare equal.

    This is the Unicode standard's canonical caseless match: normalize, fold, and normalize again, since folding
    can undo the first normalization.
    """
    return unicodedata.normalize('NFD', unicodedata.normalize('NFD', path).casefold())

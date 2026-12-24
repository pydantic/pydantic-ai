"""Parse `docs/navigation.yml`, which owns the docs site's sidebar, page routes and their aliases."""

from __future__ import annotations as _annotations

from collections.abc import Iterator
from pathlib import Path

import yaml
from pydantic import TypeAdapter
from typing_extensions import TypedDict

DOCS = Path(__file__).parent.parent / 'docs'


class NavigationEntry(TypedDict, total=False):
    path: str
    slug: str
    aliases: list[str]
    contents: list[NavigationEntry]


class Navigation(TypedDict):
    navigation: list[NavigationEntry]


def _entries(entries: list[NavigationEntry]) -> Iterator[NavigationEntry]:
    for entry in entries:
        yield entry
        yield from _entries(entry.get('contents', []))


_navigation: object = yaml.safe_load((DOCS / 'navigation.yml').read_text(encoding='utf-8'))
ENTRIES = list(_entries(TypeAdapter(Navigation).validate_python(_navigation)['navigation']))
"""Every entry in `docs/navigation.yml`, nested ones included."""

LINKED_PAGES = {entry['path'] for entry in ENTRIES if 'path' in entry}
"""The pages under `docs/` that the site publishes."""

ROUTES = {
    route: entry['path']
    for entry in ENTRIES
    if 'path' in entry and 'slug' in entry
    for route in (entry['slug'], *entry.get('aliases', []))
}
"""Each page's slug, and each alias that `docs/navigation.yml` redirects to it, mapped to the page under `docs/`."""

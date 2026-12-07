"""Every docs page, anchor, relative link and repository path named in the bundled skills exists.

The skills under `pydantic_ai_slim/pydantic_ai/.agents/skills` send coding agents to docs pages, to sections of
other skill files, and to files in this repository at a release tag. A renamed page, heading or file leaves them
pointing at nothing, and nothing else fails: the docs build doesn't read the skills, and the site's redirects hide
an old route from a reader who follows it by hand.
"""

from __future__ import annotations as _annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pytest
import yaml
from _pytest.mark import ParameterSet
from pydantic import TypeAdapter
from typing_extensions import TypedDict

ROOT = Path(__file__).parent.parent
DOCS = ROOT / 'docs'
SKILLS = ROOT / 'pydantic_ai_slim' / 'pydantic_ai' / '.agents' / 'skills'

# Docs URLs that aren't pages in `docs/navigation.yml`, because the docs site generates them.
GENERATED_DOCS_ROUTES = {'llms.txt', 'llms-full.txt'}

DOCS_URL = re.compile(r'https://pydantic\.dev/docs/ai/(?P<route>[\w./-]*?)/?(?:#(?P<anchor>[\w-]+))?(?=[)\s`>"\']|$)')
RELATIVE_LINK = re.compile(r'\]\((?P<path>(?:\.{1,2}/)*[\w./-]+\.md)(?:#(?P<anchor>[\w-]+))?\)')
SAME_FILE_LINK = re.compile(r'\]\(#(?P<anchor>[\w-]+)\)')
REPO_FILE_URL = re.compile(r'raw\.githubusercontent\.com/pydantic/pydantic-ai/v<[^>]+>/(?P<path>[\w./-]+)')
HEADING = re.compile(r'#{1,6}\s+(?P<text>.*?)\s*(?:\{#(?P<id>[\w-]+)\})?$')
FENCE = re.compile(r'^\s*(```|~~~)')


class NavigationEntry(TypedDict, total=False):
    path: str
    slug: str
    aliases: list[str]
    contents: list[NavigationEntry]


class Navigation(TypedDict):
    navigation: list[NavigationEntry]


def _routes(entries: list[NavigationEntry]) -> Iterator[tuple[str, str]]:
    for entry in entries:
        if 'path' in entry and 'slug' in entry:
            yield entry['slug'], entry['path']
            for alias in entry.get('aliases', []):
                yield alias, entry['path']
        yield from _routes(entry.get('contents', []))


_navigation: object = yaml.safe_load((DOCS / 'navigation.yml').read_text(encoding='utf-8'))
ROUTES = dict(_routes(TypeAdapter(Navigation).validate_python(_navigation)['navigation']))


def _slugify(heading: str) -> str:
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', heading).replace('`', '')
    return re.sub(r'[^\w\- ]', '', text.strip().lower()).replace(' ', '-')


@cache
def _anchors(path: Path) -> frozenset[str]:
    anchors: set[str] = set()
    in_fence = False
    for line in path.read_text(encoding='utf-8').splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and (match := HEADING.fullmatch(line)):
            anchors.add(match['id'] or _slugify(match['text']))
    return frozenset(anchors)


@dataclass(frozen=True)
class Reference:
    source: Path
    line: int
    target: str

    def __str__(self) -> str:
        return f'{self.source.relative_to(ROOT)}:{self.line}: {self.target}'


def _references(pattern: re.Pattern[str]) -> list[Reference]:
    references: list[Reference] = []
    for path in sorted(SKILLS.rglob('*.md')):
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
            references.extend(Reference(path, number, match.group(0)) for match in pattern.finditer(line))
    return references


def _params(pattern: re.Pattern[str]) -> list[ParameterSet]:
    return [pytest.param(reference, id=str(reference)) for reference in _references(pattern)]


@pytest.mark.parametrize('reference', _params(DOCS_URL))
def test_docs_url_names_a_published_page_and_section(reference: Reference):
    match = DOCS_URL.search(reference.target)
    assert match is not None
    route, anchor = match['route'], match['anchor']
    if route in GENERATED_DOCS_ROUTES:
        return
    page = ROUTES.get(route)
    assert page is not None, (
        f'{reference}: no page has the slug or alias {route!r} in `docs/navigation.yml`. Link the page by its '
        'canonical slug, not an old route the site happens to redirect.'
    )
    if anchor:
        assert anchor in _anchors(DOCS / page), f'{reference}: `docs/{page}` has no heading with the anchor #{anchor}'


@pytest.mark.parametrize('reference', _params(RELATIVE_LINK))
def test_relative_link_names_an_existing_file_and_section(reference: Reference):
    match = RELATIVE_LINK.search(reference.target)
    assert match is not None
    target = (reference.source.parent / match['path']).resolve()
    assert target.is_file(), f'{reference}: {match["path"]} does not exist'
    if match['anchor']:
        assert match['anchor'] in _anchors(target), f'{reference}: {match["path"]} has no heading #{match["anchor"]}'


@pytest.mark.parametrize('reference', _params(SAME_FILE_LINK))
def test_same_file_link_names_an_existing_section(reference: Reference):
    match = SAME_FILE_LINK.search(reference.target)
    assert match is not None
    assert match['anchor'] in _anchors(reference.source), f'{reference}: no heading #{match["anchor"]} in this file'


@pytest.mark.parametrize('reference', _params(REPO_FILE_URL))
def test_repository_file_url_names_an_existing_file(reference: Reference):
    match = REPO_FILE_URL.search(reference.target)
    assert match is not None
    assert (ROOT / match['path']).is_file(), (
        f'{reference}: {match["path"]} does not exist in this repository, so the URL fails at every future release tag'
    )

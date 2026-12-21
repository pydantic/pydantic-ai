"""Every docs page, anchor and relative link named in the bundled skills exists.

The skills bundled with `pydantic-ai-slim` and `pydantic-ai-harness` (under `.agents/skills` in each package) send
coding agents to docs pages and to sections of other skill files. A renamed page, heading or file leaves them pointing
at nothing, and nothing else fails: the docs build doesn't read the skills, and the site's redirects hide an old route
from a reader who follows it by hand.
"""

from __future__ import annotations as _annotations

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pytest
from _pytest.mark import ParameterSet

from .docs_navigation import DOCS, ROUTES

ROOT = Path(__file__).parent.parent
# The skills bundled with `pydantic-ai-slim` and with `pydantic-ai-harness`.
SKILLS = (
    ROOT / 'pydantic_ai_slim' / 'pydantic_ai' / '.agents' / 'skills',
    ROOT / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness' / '.agents' / 'skills',
)

# `llms.txt` and `llms-full.txt` aren't pages in `docs/navigation.yml`: the docs site generates them.
DOCS_URL = re.compile(
    r'https://pydantic\.dev/docs/ai/(?!llms(?:-full)?\.txt)(?P<route>[\w./-]*?)/?(?:#(?P<anchor>[\w-]+))?(?=[)\s`>"\']|[.,;:](?:\s|$)|$)'
)
RELATIVE_LINK = re.compile(r'\]\((?P<path>(?:\.{1,2}/)*[\w./-]+\.md)(?:#(?P<anchor>[\w-]+))?\)')
SAME_FILE_LINK = re.compile(r'\]\(#(?P<anchor>[\w-]+)\)')
HEADING = re.compile(r'#{1,6}\s+(?P<text>.*?)\s*(?:\{#(?P<id>[\w-]+)\})?$')
FENCE = re.compile(r'^\s*(```|~~~)')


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
    for path in sorted(path for root in SKILLS for path in root.rglob('*.md')):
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
    page = ROUTES.get(route)
    assert page is not None, (
        f'{reference}: no page has the slug or alias {route!r} in `docs/navigation.yml`. Link the page by its '
        'slug, or by an alias `docs/navigation.yml` keeps for it, not by a route that only the site redirects.'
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

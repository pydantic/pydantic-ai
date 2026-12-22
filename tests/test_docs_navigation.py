"""Every page under `docs/` is linked from `docs/navigation.yml`, or listed in `UNPUBLISHED_PAGES` with the reason.

unified-docs publishes only the pages `docs/navigation.yml` links, so a page without an entry is unreachable,
and an entry whose page does not exist fails the unified-docs build, which runs on deploy.
"""

from __future__ import annotations as _annotations

from .docs_navigation import DOCS, LINKED_PAGES

# Instructions for coding agents working in `docs/`, not pages.
AGENT_INSTRUCTION_FILES = {'AGENTS.md', 'CLAUDE.md'}

# Pages left out of `docs/navigation.yml` on purpose. Publishing one is a decision of its own: add its
# navigation entry and remove it from here.
UNPUBLISHED_PAGES = {
    'harness/mutation-testing.md': (
        "Contributor guidance for mutation-testing the harness's own filesystem and shell toolsets, "
        'not something a reader of these docs can use.'
    ),
}


PAGES = {path.relative_to(DOCS).as_posix() for path in DOCS.rglob('*.md') if path.name not in AGENT_INSTRUCTION_FILES}


def test_every_page_is_linked_unless_unpublished():
    assert sorted(PAGES - LINKED_PAGES) == sorted(UNPUBLISHED_PAGES), (
        'Link every docs page from `docs/navigation.yml`, or add it to `UNPUBLISHED_PAGES` with the reason it '
        'stays unpublished. Remove an `UNPUBLISHED_PAGES` entry once its page is linked or deleted.'
    )


def test_every_linked_page_exists():
    assert sorted(LINKED_PAGES - PAGES) == []

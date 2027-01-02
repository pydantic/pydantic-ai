"""Pax's own docs, shipped with the package and looked up by the agent on demand."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import get_close_matches
from functools import cache
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import TypeAlias

from pydantic_ai import ModelRetry, Tool
from pydantic_ai.capabilities import Capability

_PAX_DOCS: dict[str, tuple[str, str]] = {
    'readme': ('README.md', 'The product tour: what Pax does and how to start.'),
    'reference': (
        'docs/reference.md',
        'The user reference: commands, options, settings, models and accounts, the prompt, output, '
        'the agent, sessions, and using Pax from code.',
    ),
    'plugins': (
        'PLUGINS.md',
        'The plugin contract: MCP servers, credentials, the built-in plugins and integrations, and '
        'installing and managing plugins.',
    ),
    'writing-plugins': (
        'docs/writing-plugins.md',
        'Writing plugins: everything a `Plugin` declares, what its `PluginHost` reaches, and testing it.',
    ),
    'customization': (
        'pydantic_ai_pax/customization.md',
        'How to customize Pax: plugins, hooks, tools, settings, rendering, TUI menus, and models and '
        'providers, and what needs a source change.',
    ),
    'declarative-plugins': ('docs/declarative-plugins.md', 'Why the `Plugin` API declares instead of registering.'),
}
"""Pax's docs by id: the path under the project root and what the doc covers.

Docs outside the package are copied into `pydantic_ai_pax/_docs/` by the wheel's `force-include`.
"""

_HARNESS_DOCS = (
    'advisor',
    'agent37_sandbox',
    'announce_current_time',
    'approval_reviewer',
    'ask_user',
    'background_tools',
    'boxd_sandbox',
    'boxlite_sandbox',
    'bubblewrap_sandbox',
    'cdp_browser',
    'code_mode',
    'coder',
    'compaction',
    'computer_use',
    'conversation_search',
    'day_ai',
    'daytona_sandbox',
    'deny_unanswered',
    'detect_loops',
    'e2b_sandbox',
    'file_system',
    'freehand',
    'github',
    'google_workspace',
    'grain',
    'guardrails',
    'ipython_code_mode',
    'keenable',
    'kubernetes_sandbox',
    'label_cross_model_history',
    'linear',
    'logfire_mcp',
    'macroscope',
    'memory',
    'modal_sandbox',
    'notion',
    'opensandbox_sandbox',
    'ordinal',
    'peers',
    'permissions',
    'plan_mode',
    'planning',
    'posthog',
    'pydantic_ai_docs',
    'pylon',
    'refine_output',
    'repair_tool_arguments',
    'render_sandbox',
    'repo_context',
    'report_stale_files',
    'report_tool_errors',
    'require_verification',
    'shell',
    'skills',
    'slack',
    'smart_search',
    'smol_sandbox',
    'spend_limits',
    'sprites_sandbox',
    'step_persistence',
    'sub_agents',
    'timers',
    'tool_call_judge',
    'tool_output_limits',
    'warn_on_cache_busts',
    'work_log',
    'wrap_up_at_limits',
)
"""The harness capabilities Pax uses, `Coder`'s included, whose READMEs ship in the `pydantic-ai-harness` package."""

_DOC_IDS = (*_PAX_DOCS, *(f'harness/{name}' for name in _HARNESS_DOCS))

_READ_LIMIT = 50_000
"""Characters `read_pax_docs` returns before it answers with an outline instead."""

_SEARCH_RESULTS = 10
_SNIPPET_WIDTH = 160
_STOP_WORDS = frozenset(
    {'and', 'are', 'can', 'does', 'for', 'how', 'the', 'this', 'that', 'what', 'with', 'you', 'your'}
)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_FENCE = re.compile(r'\s*(`{3,}|~{3,})')
_HEADING = re.compile(r'(#{1,6})\s+(.+?)(?:\s+#+)?\s*$')
_SLUG_DROP = re.compile(r'[^\w\- ]')
_WORD = re.compile(r'\w+')

CAPABILITY_ID = 'pax_customization'
LEGACY_CAPABILITY_ID = 'clai_customization'
_DESCRIPTION = (
    'Use when asked to customize Pax itself (plugins, CLI UX/UI, commands, rendering, TUI menus, '
    'models or providers), or when asked about Pax commands, settings, sessions, or its harness '
    'capabilities. Load to search or read the installed docs; do not assume plugin APIs exist.'
)


def _hint(*, search: str, read: str) -> str:
    return (
        'For questions about Pax itself (its commands, settings, models, sessions, plugins, or the harness '
        f'capabilities it runs on), look in its docs with {search} and {read}. '
        'When asked to customize Pax itself (plugins, CLI UX/UI, commands, rendering, TUI menus, models or '
        f"providers), first call {read} with the path 'customization'. It documents supported APIs and "
        'boundaries. Do not assume plugin APIs exist.'
    )


@dataclass(frozen=True, kw_only=True)
class _Section:
    path: str
    title: str
    level: int
    start: int
    """Index of the heading line."""
    body_end: int
    """End of the section's own text, where the next heading starts."""
    end: int
    """End of the section with its subsections."""


@dataclass(frozen=True, kw_only=True)
class _Doc:
    id: str
    description: str
    lines: list[str]
    sections: list[_Section]

    def text(self, start: int = 0, end: int | None = None) -> str:
        return ''.join(self.lines[start:end])


@cache
def _doc(doc_id: str) -> _Doc:
    if doc_id in _PAX_DOCS:
        source, description = _PAX_DOCS[doc_id]
        package = files('pydantic_ai_pax')
        relative = PurePosixPath(source)
        if relative.parts[0] == 'pydantic_ai_pax':
            text = package.joinpath(*relative.parts[1:]).read_text(encoding='utf-8')
        else:
            packaged = package.joinpath('_docs').joinpath(relative.name)
            if packaged.is_file():
                text = packaged.read_text(encoding='utf-8')
            else:
                # Editable installs read the checkout, before `force-include` has copied the docs.
                text = (_PROJECT_ROOT / source).read_text(encoding='utf-8')
    else:
        name = doc_id.removeprefix('harness/')
        text = files('pydantic_ai_harness').joinpath(name).joinpath('README.md').read_text(encoding='utf-8')
        # A harness README's first sentence, past its title, notes, and links.
        prose = next(block for block in text.split('\n\n') if not block.lstrip().startswith(('#', '>', '[', '!', '|')))
        description = ' '.join(prose.split()).split('. ')[0].rstrip('.') + '.'
    lines = text.splitlines(keepends=True)
    return _Doc(id=doc_id, description=description, lines=lines, sections=_sections(doc_id, lines))


def _headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """The line index, level, and title of each heading outside a code fence."""
    headings: list[tuple[int, int, str]] = []
    fence = ''
    for index, line in enumerate(lines):
        if match := _FENCE.match(line):
            marker = match.group(1)
            if not fence:
                fence = marker
            elif marker.startswith(fence):
                fence = ''
        elif not fence and (match := _HEADING.match(line)):
            headings.append((index, len(match.group(1)), match.group(2)))
    return headings


def _sections(doc_id: str, lines: list[str]) -> list[_Section]:
    headings = _headings(lines)
    sections: list[_Section] = []
    seen: dict[str, int] = {}
    for position, (start, level, title) in enumerate(headings):
        later = headings[position + 1 :]
        end = next((index for index, other, _ in later if other <= level), len(lines))
        # The anchor GitHub gives a heading, so a doc's own `#links` are valid paths.
        slug = _SLUG_DROP.sub('', title.lower()).replace(' ', '-')
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        sections.append(
            _Section(
                path=f'{doc_id}#{slug}-{count}' if count else f'{doc_id}#{slug}',
                title=title,
                level=level,
                start=start,
                body_end=later[0][0] if later else len(lines),
                end=end,
            )
        )
    return sections


def _outline(sections: list[_Section]) -> str:
    top = min(section.level for section in sections)
    return '\n'.join(f'{"  " * (section.level - top)}- {section.path}: {section.title}' for section in sections)


def _read_pax_docs(path: str = '') -> str:
    """Read Pax's docs: the list of docs, one doc, or one section of a doc.

    The docs ship with the installed package: Pax's user reference, plugin contract, and
    customization guide, and the READMEs of the harness capabilities it runs on. A long doc
    returns an outline of section paths. A long section returns its own text (truncated if
    needed), followed by an outline of any subsections.

    Args:
        path: Empty to list the docs. A doc id such as `reference` or `harness/coder` for that doc.
            `doc#section` such as `reference#saved-api-keys` for one section with its subsections.
            `search_pax_docs` returns section paths.
    """
    return _read_docs(path, read='read_pax_docs', search='search_pax_docs')


def _read_clai_docs(path: str = '') -> str:
    """Read Pax's docs: the list of docs, one doc, or one section of a doc.

    The docs ship with the installed package: Pax's user reference, plugin contract, and
    customization guide, and the READMEs of the harness capabilities it runs on. A long doc
    returns an outline of section paths. A long section returns its own text (truncated if
    needed), followed by an outline of any subsections.

    Args:
        path: Empty to list the docs. A doc id such as `reference` or `harness/coder` for that doc.
            `doc#section` such as `reference#saved-api-keys` for one section with its subsections.
            `search_clai_docs` returns section paths.
    """
    return _read_docs(path, read='read_clai_docs', search='search_clai_docs')


def _read_docs(path: str, *, read: str, search: str) -> str:
    path = path.strip()
    if not path:
        lines = [f'Pax docs. Read one with {read}(path), or find a section with {search}(query).', '']
        for doc_id in _DOC_IDS:
            doc = _doc(doc_id)
            lines.append(f'- {doc_id} ({len(doc.text()) // 1000} KB): {doc.description}')
        return '\n'.join(lines)
    doc_id, _, anchor = path.partition('#')
    if doc_id not in _DOC_IDS:
        close = get_close_matches(doc_id, _DOC_IDS, n=3, cutoff=0.5)
        hint = f' Did you mean {", ".join(close)}?' if close else ''
        raise ModelRetry(f'There is no Pax doc {doc_id!r}.{hint} Call {read} with no path to list the docs.')
    doc = _doc(doc_id)
    if not anchor:
        text = doc.text()
        if len(text) <= _READ_LIMIT:
            return text
        return (
            f'{doc.id} is {len(text) // 1000} KB, too long to read whole. Read a section by its path:\n\n'
            f'{_outline(doc.sections)}'
        )
    return _read_section(doc, anchor)


def _read_section(doc: _Doc, anchor: str) -> str:
    by_anchor = {section.path.partition('#')[2]: section for section in doc.sections}
    section = by_anchor.get(anchor)
    if section is None:
        close = get_close_matches(anchor, list(by_anchor), n=3)
        hint = f' Did you mean {", ".join(f"{doc.id}#{other}" for other in close)}?' if close else ''
        raise ModelRetry(f'{doc.id} has no section {anchor!r}.{hint} Read {doc.id!r} for its outline.')
    text = doc.text(section.start, section.end)
    if len(text) <= _READ_LIMIT:
        return text
    own = doc.text(section.start, section.body_end)
    if len(own) > _READ_LIMIT:
        own = f'{own[:_READ_LIMIT]}\n\n[Truncated at {_READ_LIMIT} characters.]\n'
    subsections = [other for other in doc.sections if section.body_end <= other.start < section.end]
    if not subsections:
        return own
    return f'{own}\nThis section is too long to read whole. Read a subsection by its path:\n\n{_outline(subsections)}'


_SearchResult: TypeAlias = tuple[int, int, int, str, str]
"""A section's match: how many words, how many in its heading, how often they occur, its path, and its summary."""


def _search_pax_docs(query: str) -> str:
    """Search Pax's docs and return the best matching sections, with a short snippet of each.

    Matches words, and words that contain them, in the headings and text of every doc
    `read_pax_docs` lists.
    Read a result in full with `read_pax_docs(path)`.

    Args:
        query: Words to look for, such as `saved api keys` or `plugin settings menu`.
    """
    return _search_docs(query, read='read_pax_docs')


def _search_clai_docs(query: str) -> str:
    """Search Pax's docs and return the best matching sections, with a short snippet of each.

    Matches words, and words that contain them, in the headings and text of every doc
    `read_clai_docs` lists.
    Read a result in full with `read_clai_docs(path)`.

    Args:
        query: Words to look for, such as `saved api keys` or `plugin settings menu`.
    """
    return _search_docs(query, read='read_clai_docs')


def _search_docs(query: str, *, read: str) -> str:
    words = _WORD.findall(query.lower())
    terms = [word for word in words if len(word) > 2 and word not in _STOP_WORDS] or words
    if not terms:
        raise ModelRetry('Search for at least one word.')
    scored: list[_SearchResult] = []
    for doc_id in _DOC_IDS:
        doc = _doc(doc_id)
        for section in doc.sections:
            if (result := _search_result(doc, section, terms)) is not None:
                scored.append(result)
    if not scored:
        return f'No Pax docs section matches {query!r}. Call {read} with no path to list the docs.'
    # Sections that match more of the words first, then more of them in the heading, then more often.
    scored.sort(key=lambda result: (-result[0], -result[1], -result[2], result[3]))
    results = '\n'.join(summary for *_, summary in scored[:_SEARCH_RESULTS])
    return f'{results}\n\nRead a section with {read}(path).'


def _search_result(doc: _Doc, section: _Section, terms: list[str]) -> _SearchResult | None:
    title = section.title.lower()
    body = doc.lines[section.start + 1 : section.body_end]
    text = ''.join(body).lower()
    matched = [term for term in terms if term in title or term in text]
    if not matched:
        return None
    in_title = sum(term in title for term in matched)
    score = sum(text.count(term) for term in matched)
    summary = f'- {section.path}: {section.title}'
    if (snippet := _snippet(body, matched)) is not None:
        summary += f'\n  {snippet}'
    return (len(matched), in_title, score, section.path, summary)


def _snippet(body: list[str], matched: list[str]) -> str | None:
    """The first matching line, cut to a window around the term."""
    for line in body:
        excerpt = line.strip()
        lowered = excerpt.lower()
        if found := [lowered.find(term) for term in matched if term in lowered]:
            start = max(0, min(found) - _SNIPPET_WIDTH // 3)
            end = start + _SNIPPET_WIDTH
            return f'{"..." if start else ""}{excerpt[start:end]}{"..." if end < len(excerpt) else ""}'
    return None


class PaxDocs(Capability[None]):
    """Search and read installed Pax docs, exposed only after the model loads this capability."""

    def __init__(self) -> None:
        """Offer the docs as a deferred capability; no doc is read until a tool is called."""
        super().__init__(
            id=CAPABILITY_ID,
            description=_DESCRIPTION,
            defer_loading=True,
            instructions=_hint(search='search_pax_docs', read='read_pax_docs'),
            tools=[Tool(_search_pax_docs, name='search_pax_docs'), Tool(_read_pax_docs, name='read_pax_docs')],
        )


class ClaiDocs(Capability[None]):
    """The former docs capability. New agents should use `PaxDocs`."""

    def __init__(self) -> None:
        super().__init__(
            id=LEGACY_CAPABILITY_ID,
            description=_DESCRIPTION,
            defer_loading=True,
            instructions=_hint(search='search_clai_docs', read='read_clai_docs'),
            tools=[Tool(_search_clai_docs, name='search_clai_docs'), Tool(_read_clai_docs, name='read_clai_docs')],
        )

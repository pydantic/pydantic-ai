"""A capability decides what text may do from the record, never from the text.

The record is a part's source, and the authority it reaches the model with is
`effective_authority(part)`. A capability that instead reads `.authority`
off a source, or looks for a frame tag such as `<pyai:tool_result>` or `<system>` in text, decides from something
the text or a lower-authority author can shape. The scan parses every capability module in core and the Harness and
finds each of those two kinds of site; `DECISION_SITES` lists them with the reason each is safe. A new site fails
`test_every_decision_site_is_classified` until it is listed with a reason, which a reviewer checks (#14489).

These are unit tests: the scan reads the library's source, so no provider request and no VCR cassette is involved.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

from .manifests import Exempt, assert_classified

REPO = Path(__file__).resolve().parent.parent
CORE = 'pydantic_ai_slim/pydantic_ai/capabilities/'
HARNESS = 'src/pydantic_ai_harness/pydantic_ai_harness/'
ROOTS = (REPO / CORE, REPO / HARNESS)
"""Capability code: core's capabilities and every Harness package. Core's rendering, which applies the record, isn't."""

Site = tuple[str, str, str]
"""`(module path relative to the repo, enclosing qualified function name, kind)`, numbered `#2`, `#3` as in C3."""

AUTHORITY_READ = 'authority-read'
"""`x.authority` or `getattr(x, 'authority')` on anything but `self`, whose `authority` is its own configured level."""
FRAME_MATCH = 'frame-match'
"""A comparison, string search or regex over a frame tag, or a call to one of core's frame detectors."""

_FRAME_DETECTORS = frozenset({'resembles_frame', 'lookalike_tags', 'frame_tag_lookalike'})
"""Core's functions that tell whether text contains a frame tag."""
_FRAMING_MODULES = frozenset({'pydantic_ai._framing', 'pydantic_ai.framing'})
_TAG_FACTORIES = frozenset({'register_tag', 'framework_tag'})
"""Calls whose result is a tag name, so a module-level name assigned from one is a tag."""
_TAG_RENDERERS = frozenset({'open_tag', 'close_tag', 'frame_tags', 'capability_frame_tags'})
"""Calls whose result is a tag's text, so matching on one is matching a tag."""
_FRAME_TAG_TEXT = re.compile(r'pyai:|<[^>]{0,12}?system\b')
"""A literal that names a framework frame or the `<system>` voice tag, as text or as a regex such as `<\\s*system`."""
_MATCHING_METHODS = frozenset(
    {
        'startswith',
        'endswith',
        'find',
        'rfind',
        'index',
        'rindex',
        'count',
        'split',
        'rsplit',
        'partition',
        'rpartition',
        'removeprefix',
        'removesuffix',
    }
)
_REGEX_FUNCTIONS = frozenset({'compile', 'search', 'match', 'fullmatch', 'findall', 'finditer', 'split'})


def _call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_authority(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value == 'authority'


def _tag_names(tree: ast.Module) -> frozenset[str]:
    """The names in a module that hold a framework tag: imported from core's framing modules, or assigned from a tag
    factory such as `register_tag`."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in _FRAMING_MODULES:
            names.update(alias.asname or alias.name for alias in node.names if alias.name.isupper())
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        if isinstance(value, ast.Call) and _call_name(value.func) in _TAG_FACTORIES:
            names.update(target.id for target in targets if isinstance(target, ast.Name))
    return frozenset(names)


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str, tags: frozenset[str]) -> None:
        self.path = path
        self.tags = tags
        self.scope: list[str] = []
        self.sites: dict[Site, int] = {}
        self._seen: Counter[Site] = Counter()
        self._in_match = False
        """Inside a frame match already found, so a match nested in it is the same site."""

    def _add(self, kind: str, node: ast.expr) -> None:
        if kind == FRAME_MATCH and self._in_match:
            return
        function = '.'.join(self.scope) or '<module>'
        self._seen[(self.path, function, kind)] += 1
        count = self._seen[(self.path, function, kind)]
        self.sites[(self.path, function if count == 1 else f'{function}#{count}', kind)] = node.lineno

    def _scoped(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

    def _mentions_tag(self, node: ast.expr) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and _FRAME_TAG_TEXT.search(sub.value):
                return True
            if isinstance(sub, (ast.Name, ast.Attribute)) and _call_name(sub) in self.tags:
                return True
            if isinstance(sub, ast.Call) and _call_name(sub.func) in _TAG_RENDERERS:
                return True
        return False

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            node.attr == 'authority'
            and isinstance(node.ctx, ast.Load)
            and not (isinstance(node.value, ast.Name) and node.value.id == 'self')
        ):
            self._add(AUTHORITY_READ, node)
        self.generic_visit(node)

    def _matched(self, node: ast.Compare | ast.Call) -> None:
        self._add(FRAME_MATCH, node)
        outer, self._in_match = self._in_match, True
        self.generic_visit(node)
        self._in_match = outer

    def visit_Compare(self, node: ast.Compare) -> None:
        if any(self._mentions_tag(operand) for operand in (node.left, *node.comparators)):
            self._matched(node)
        else:
            self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        if name == 'getattr' and any(_is_authority(arg) for arg in node.args[1:2]):
            self._add(AUTHORITY_READ, node)
        if name in _FRAME_DETECTORS or (
            isinstance(node.func, ast.Attribute)
            and (
                (name in _MATCHING_METHODS and self._mentions_tag(node))
                or (
                    name in _REGEX_FUNCTIONS
                    and _call_name(node.func.value) == 're'
                    and any(self._mentions_tag(arg) for arg in node.args)
                )
            )
        ):
            self._matched(node)
        else:
            self.generic_visit(node)


def scan_source_lines(path: str, source: str) -> dict[Site, int]:
    """The decision sites in one module's `source`, reported under `path`, each with the line it is on."""
    tree = ast.parse(source, filename=path)
    visitor = _Visitor(path, _tag_names(tree))
    visitor.visit(tree)
    return visitor.sites


def _python_files() -> Iterator[Path]:
    for root in ROOTS:
        yield from sorted(root.rglob('*.py'))


def scan_decision_site_lines() -> dict[Site, int]:
    sites: dict[Site, int] = {}
    for file in _python_files():
        sites |= scan_source_lines(file.relative_to(REPO).as_posix(), file.read_text())
    return sites


_BUILDS_A_WORKSPACE = (
    "the level of a workspace, not of a source: it decides how far to lower the workspace or the capability's own "
    'operator-voice text before anything is read, so a file can only lose authority by it'
)

DECISION_SITES: dict[Site, str] = {
    (HARNESS + 'conversation_search/_source.py', 'delta_keys', AUTHORITY_READ): (
        "hashes an `InstructionDeltaPart`'s stored fields into the storage key `SqliteIndexedHistorySource` keeps; "
        'decides nothing about what the part may do'
    ),
    (HARNESS + 'memory/_capability.py', '_store_source', AUTHORITY_READ): (
        "UNVERIFIED: picks the snapshot's recorded author: the agent's earlier runs (`Memory`'s own source) when "
        "`MEMORY.md` is at `'operator'`, its `WorkspaceSource` below it. It builds the record, which "
        '`effective_authority` then applies, and never raises what the file may do'
    ),
    (HARNESS + 'repo_context/_capability.py', 'RepoContext.for_run', AUTHORITY_READ): _BUILDS_A_WORKSPACE,
    (HARNESS + 'repo_context/_capability.py', 'RepoContext.before_run', AUTHORITY_READ): (
        "UNVERIFIED: loads an instruction file into the operator's instructions only when its path is at "
        "`'operator'` in the workspace when it is read; the level comes from `authority_of`, as a `WorkspaceSource` "
        "would record it, not from the file's text (#18167 moves this onto one workspace primitive)"
    ),
    (HARNESS + 'repo_context/_capability.py', 'RepoContext._inventory_loaded_files', AUTHORITY_READ): (
        'UNVERIFIED: lists the files `before_run` loads, by the same path level, so the label list matches what '
        'was loaded'
    ),
    (HARNESS + 'report_stale_files/_capability.py', 'ReportStaleFiles._notice', AUTHORITY_READ): (
        "records the least trusted of the changed files' `WorkspaceSource`s as the notice's source: it chooses "
        'the record, and can only lower it'
    ),
    (HARNESS + 'report_stale_files/_capability.py', '_render', FRAME_MATCH): (
        "keeps a path that looks like a framework frame out of the notice's operator-voice text, counting it "
        'instead: a filter that only removes text, never a decision that grants anything'
    ),
    (HARNESS + 'sub_agents/_toolset.py', '_with_parent_authority', AUTHORITY_READ): _BUILDS_A_WORKSPACE,
}
"""Every site the scan finds in capability code, with the reason it is safe, which a reviewer can check.

A reason says what the read decides and why the text can't move it. Start it with `KNOWN: <issue>` for a site that
decides from the text, and with `UNVERIFIED: <why>` for one listed without the voice-authority lead's confirmation:
both are debts, not approvals.
"""


def test_every_decision_site_is_classified():
    sites = scan_decision_site_lines()
    described = {site: f'{site[0]}:{line} {site[1]} {site[2]}' for site, line in sites.items()}
    unlisted = sorted(described[site] for site in sites.keys() - DECISION_SITES.keys())
    assert not unlisted, (
        'Decide from `effective_authority(part)`, or add each site to `DECISION_SITES` with its reason:\n'
        + '\n'.join(unlisted)
    )
    assert_classified(
        sites,
        {site: Exempt(reason) for site, reason in DECISION_SITES.items()},
        complete_walk=True,
        table_name='DECISION_SITES',
    )


_BROKEN_CAPABILITY = """
from pydantic_ai.capabilities import AbstractCapability

class TrustsOperatorFiles(AbstractCapability[None]):
    async def before_model_request(self, ctx, request_context):
        for part in ctx.messages[-1].parts:
            if part.source.authority == 'operator':
                self.follow(part.content)
        return request_context
"""


def test_a_capability_that_reads_authority_off_a_source_is_a_site():
    """The shape the check exists for: a capability that trusts a part because its source says `'operator'`."""
    assert scan_source_lines('m.py', _BROKEN_CAPABILITY) == {
        ('m.py', 'TrustsOperatorFiles.before_model_request', AUTHORITY_READ): 7
    }


@pytest.mark.parametrize(
    'source, expected',
    [
        ("def f(part):\n    return part.source.authority == 'operator'", {('m.py', 'f', AUTHORITY_READ)}),
        ("def f(source):\n    return getattr(source, 'authority')", {('m.py', 'f', AUTHORITY_READ)}),
        ('class C:\n    def f(self):\n        return self.authority', set[Site]()),
        ('def f(part):\n    return effective_authority(part)', set[Site]()),
        ("def f(text):\n    return '<pyai:tool_result' in text", {('m.py', 'f', FRAME_MATCH)}),
        ("def f(text):\n    return text.startswith('<system>')", {('m.py', 'f', FRAME_MATCH)}),
        ("def f(text):\n    return re.search(r'<\\s*system', text)", {('m.py', 'f', FRAME_MATCH)}),
        ('def f(text):\n    return resembles_frame(text)', {('m.py', 'f', FRAME_MATCH)}),
        (
            'from pydantic_ai._framing import TOOL_RESULT_TAG\ndef f(text):\n    return TOOL_RESULT_TAG in text',
            {('m.py', 'f', FRAME_MATCH)},
        ),
        (
            "_TAG = register_tag('note')\ndef f(text):\n    return text.find(open_tag(_TAG)) >= 0",
            {('m.py', 'f', FRAME_MATCH)},
        ),
        ("_TAG = register_tag('note')\ndef f(text):\n    return _TAG in text", {('m.py', 'f', FRAME_MATCH)}),
        ("_TAG: Final = register_tag('note')\ndef f(text):\n    return _TAG in text", {('m.py', 'f', FRAME_MATCH)}),
        # Not sites: building a frame, a docstring that names a tag, and a tag-like name not from framing.
        ("_TAG = register_tag('note')\ndef f(text):\n    return wrap(_TAG, text)", set[Site]()),
        ('def f():\n    """Wraps it in `<pyai:data>`."""\n    return 1', set[Site]()),
        ("_IMAGE_TAG = 'v1'\ndef f(image):\n    return image == _IMAGE_TAG", set[Site]()),
        ('def f(source, name):\n    return getattr(source, name), handlers[0]()', set[Site]()),
    ],
)
def test_the_scan_detects(source: str, expected: set[Site]):
    assert set(scan_source_lines('m.py', source)) == expected

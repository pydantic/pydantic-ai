"""What the static site scans share: a site's key, its numbering, and the walk over library source.

`tests/role_sites.py` and `tests/decision_sites.py` each subclass `SiteVisitor` with the sites they look for.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

Site = tuple[str, str, str]
"""`(module path relative to the repo, enclosing qualified function name, kind)`.

A function with several sites of one kind names its second `function#2`, its third `function#3`, and so on, in source
order, so that adding one more such site to a listed function is a new site rather than a silent repeat. The ordinal
is a position, not the code: a site added before the others shifts them, so a scan also gives each site's line for a
reviewer to read the code the reason is about.
"""


def call_name(node: ast.expr) -> str | None:
    """The name a call or reference ends in: `f` for `f` and for `a.b.f`."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


class SiteVisitor(ast.NodeVisitor):
    """Tracks the enclosing qualified name and records each site under it, numbered as `Site` describes."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.scope: list[str] = []
        self.sites: dict[Site, int] = {}
        self._seen: Counter[Site] = Counter()

    def add(self, kind: str, node: ast.expr | ast.pattern) -> None:
        function = '.'.join(self.scope) or '<module>'
        self._seen[(self.path, function, kind)] += 1
        count = self._seen[(self.path, function, kind)]
        self.sites[(self.path, function if count == 1 else f'{function}#{count}', kind)] = node.lineno

    def _scoped(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped


def scan_roots(roots: Iterable[Path], scan_source_lines: Callable[[str, str], dict[Site, int]]) -> dict[Site, int]:
    """Every site under `roots`, found by parsing each module with `scan_source_lines`, each with its line."""
    sites: dict[Site, int] = {}
    for root in roots:
        for file in sorted(root.rglob('*.py')):
            sites |= scan_source_lines(file.relative_to(REPO).as_posix(), file.read_text())
    return sites

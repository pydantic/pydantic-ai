"""What the static site scans share: a site's key, its numbering, and the walk over library source.

`tests/role_sites.py` and `tests/decision_sites.py` each subclass `SiteVisitor` with the sites they look for.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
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
        self._handlers: dict[type[ast.AST], Callable[[ast.AST], object]] = {}

    # A scan visits every node of the library, so `visit` and `generic_visit` do what `ast.NodeVisitor`'s do with
    # less work per node: handlers are looked up once per node type, and a node with neither fields nor a handler,
    # such as `ast.Load`, is not visited.
    def visit(self, node: ast.AST) -> None:
        node_type = type(node)
        handler = self._handlers.get(node_type)
        if handler is None:
            handler = self._handlers[node_type] = getattr(self, f'visit_{node_type.__name__}', self.generic_visit)
        if node._fields or handler != self.generic_visit:
            handler(node)

    def generic_visit(self, node: ast.AST) -> None:
        for field in node._fields:
            value: object = getattr(node, field, None)
            if isinstance(value, ast.AST):
                self.visit(value)
            elif isinstance(value, list):
                # Strict pyright reports the `list[Unknown]` that `isinstance` narrows to, even on a typed assignment.
                items: list[object] = value  # pyright: ignore[reportUnknownVariableType]
                for item in items:
                    if isinstance(item, ast.AST):
                        self.visit(item)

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


def parse_roots(roots: Iterable[Path]) -> dict[str, ast.Module]:
    """Every module under `roots`, parsed, by its path relative to the repo. A file under two roots is parsed once."""
    trees: dict[str, ast.Module] = {}
    for root in roots:
        for file in sorted(root.rglob('*.py')):
            path = file.relative_to(REPO).as_posix()
            if path not in trees:
                trees[path] = ast.parse(file.read_text(), filename=path)
    return trees


def scan_roots(
    roots: Iterable[Path], trees: Mapping[str, ast.Module], scan_tree: Callable[[str, ast.Module], dict[Site, int]]
) -> dict[Site, int]:
    """Every site in the `trees` under `roots`, found by scanning each with `scan_tree`, each with its line."""
    sites: dict[Site, int] = {}
    for root in roots:
        prefix = f'{root.relative_to(REPO).as_posix()}/'
        for path, tree in trees.items():
            if path.startswith(prefix):
                sites |= scan_tree(path, tree)
    return sites

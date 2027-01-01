"""Static scan for every place capability code decides what text may do from something other than the record.

`tests/test_capability_decides_from_the_record.py` compares what `scan_decision_site_lines` finds with its reviewed
allowlist. The scan only reads the parsed source (the `library_trees` fixture). It finds two kinds of site:

- an authority read: `x.authority` or `getattr(x, 'authority')` on anything but `self`, whose `authority` is its own
  configured level;
- a frame match: a comparison, `match` case, string method or regex over a frame tag, or a call to one of core's
  frame detectors. A frame tag is a literal naming a `pyai:` frame or the `<system>` voice tag, a tag renderer's
  result such as `open_tag(...)`, or a name holding one anywhere in the module: imported from core's framing
  modules or read off one (`_framing.TOOL_RESULT_TAG`), assigned such a literal, a collection of them, a
  `register_tag` result or a renderer's result, or a loop variable over a collection of tags.

It reads one module at a time, so a tag that reaches a comparison through another module's constant or a function's
return value is not followed.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Mapping
from pathlib import PurePosixPath

from .site_scan import REPO, Site, SiteVisitor, call_name, scan_roots

CORE = 'pydantic_ai_slim/pydantic_ai/capabilities/'
HARNESS = 'src/pydantic_ai_harness/pydantic_ai_harness/'
PAX_CAPABILITIES = 'src/pydantic_ai_pax/pydantic_ai_pax/builtin_plugins/'
ROOTS = (REPO / CORE, REPO / HARNESS, REPO / PAX_CAPABILITIES)
"""Capability code: core's capabilities, every Harness package and the capabilities Pax's plugins add.

Core's rendering, which applies the record, isn't capability code, and neither is the rest of Pax, which sets the
level of the workspaces it builds rather than deciding what a part's text may do.
"""

AUTHORITY_READ = 'authority-read'
FRAME_MATCH = 'frame-match'

_FRAME_DETECTORS = frozenset({'resembles_frame', 'lookalike_tags', 'frame_tag_lookalike'})
"""Core's functions that tell whether text contains a frame tag."""
_FRAMING_MODULES = frozenset({'pydantic_ai._framing', 'pydantic_ai.framing'})
_TAG_FACTORIES = frozenset({'register_tag', 'framework_tag'})
"""Calls whose result is a tag name, so a name assigned from one, anywhere in the module, is a tag."""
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
        'replace',
    }
)
_REGEX_FUNCTIONS = frozenset({'compile', 'search', 'match', 'fullmatch', 'findall', 'finditer', 'split', 'sub', 'subn'})


def _is_authority(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value == 'authority'


def _is_tag_value(node: ast.expr | None) -> bool:
    if isinstance(node, ast.Call):
        return call_name(node.func) in _TAG_FACTORIES | _TAG_RENDERERS
    if not isinstance(node, (ast.Constant, ast.Tuple, ast.List, ast.Set)):
        return False
    return any(
        isinstance(sub, ast.Constant) and isinstance(sub.value, str) and bool(_FRAME_TAG_TEXT.search(sub.value))
        for sub in ast.walk(node)
    )


class _ModuleNames:
    """The names in a module that hold a frame tag, and those that refer to `re` or to one of its functions.

    Names aren't scoped: a name assigned a tag anywhere in the module counts as a tag everywhere in it, which can only
    add sites, never hide one.
    """

    def __init__(self, tree: ast.Module, path: str) -> None:
        self.tags: set[str] = set()
        self.re_modules: set[str] = {'re'}
        self.re_functions: set[str] = set()
        self.framing_modules: set[str] = set()
        """Local names bound to one of core's framing modules, so an uppercase attribute read off one is a tag."""
        self.detectors: set[str] = set(_FRAME_DETECTORS)
        """Core's frame detectors under the names this module calls them by, aliases included."""
        bindings: list[tuple[list[ast.expr], ast.expr]] = []
        for node in ast.walk(tree):
            module = _imported_module(node, path) if isinstance(node, ast.ImportFrom) else None
            if isinstance(node, ast.Import):
                self.re_modules.update(alias.asname or alias.name for alias in node.names if alias.name == 're')
            elif isinstance(node, ast.ImportFrom) and module == 're':
                self.re_functions.update(
                    alias.asname or alias.name for alias in node.names if alias.name in _REGEX_FUNCTIONS
                )
            if isinstance(node, ast.Import):
                self.framing_modules.update(
                    alias.asname or alias.name.rpartition('.')[2]
                    for alias in node.names
                    if alias.name in _FRAMING_MODULES
                )
            elif isinstance(node, ast.ImportFrom) and module == 'pydantic_ai':
                self.framing_modules.update(
                    alias.asname or alias.name
                    for alias in node.names
                    if f'pydantic_ai.{alias.name}' in _FRAMING_MODULES
                )
            if isinstance(node, ast.ImportFrom) and module in _FRAMING_MODULES:
                self.tags.update(alias.asname or alias.name for alias in node.names if alias.name.isupper())
                self.detectors.update(
                    alias.asname or alias.name for alias in node.names if alias.name in _FRAME_DETECTORS
                )
            if isinstance(node, ast.Assign):
                bindings.append((node.targets, node.value))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                bindings.append(([node.target], node.value))
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                bindings.append(([node.target], node.iter))
        # Repeated until nothing changes, so a name bound from another tag name counts wherever either is bound.
        while True:
            found = {
                name
                for targets, value in bindings
                if self._holds_tags(value)
                for target in targets
                for name in _bound_names(target)
            }
            if found <= self.tags:
                break
            self.tags |= found

    def _holds_tags(self, node: ast.expr) -> bool:
        """A tag value, a name holding one, a tag read off a framing module, or a collection of those."""
        if _is_tag_value(node) or (isinstance(node, (ast.Name, ast.Attribute)) and call_name(node) in self.tags):
            return True
        if isinstance(node, ast.Attribute) and node.attr.isupper() and call_name(node.value) in self.framing_modules:
            return True
        return isinstance(node, (ast.Tuple, ast.List, ast.Set)) and any(self._holds_tags(elt) for elt in node.elts)


def _imported_module(node: ast.ImportFrom, path: str) -> str | None:
    """The absolute name of the module `node` imports from, a relative import resolved against the file at `path`."""
    if not node.level:
        return node.module
    package = PurePosixPath(path).parent.parts
    # Only core reaches core's framing modules by a relative import, and core's modules are under `pydantic_ai_slim/`.
    if package[:1] != ('pydantic_ai_slim',):
        return None
    base = package[1 : len(package) - node.level + 1]
    return '.'.join([*base, *([node.module] if node.module else [])])


def _bound_names(target: ast.expr) -> Iterator[str]:
    """The names an assignment target binds, as `_mentions_tag` looks them up.

    Every name in an unpacking, so `opening, closing = frame_tags(...)` gives both, and an attribute's own name, so
    `self._opener = open_tag(...)` gives `_opener` and not `self`. A subscript binds no name.
    """
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Attribute):
        yield target.attr
    elif isinstance(target, ast.Starred):
        yield from _bound_names(target.value)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _bound_names(elt)


class _Visitor(SiteVisitor):
    def __init__(self, path: str, names: _ModuleNames) -> None:
        super().__init__(path)
        self.names = names
        self._in_match = False
        """Inside a frame match already found, so a match nested in it is the same site."""

    def add(self, kind: str, node: ast.expr | ast.pattern) -> None:
        if kind == FRAME_MATCH and self._in_match:
            return
        super().add(kind, node)

    def _mentions_tag(self, node: ast.expr) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and _FRAME_TAG_TEXT.search(sub.value):
                return True
            if isinstance(sub, (ast.Name, ast.Attribute)) and call_name(sub) in self.names.tags:
                return True
            if isinstance(sub, ast.Call) and call_name(sub.func) in _TAG_RENDERERS:
                return True
            if (
                isinstance(sub, ast.Attribute)
                and sub.attr.isupper()
                and call_name(sub.value) in self.names.framing_modules
            ):
                return True
        return False

    def _is_regex_call(self, func: ast.expr) -> bool:
        if isinstance(func, ast.Name):
            return func.id in self.names.re_functions
        return (
            isinstance(func, ast.Attribute)
            and func.attr in _REGEX_FUNCTIONS
            and call_name(func.value) in self.names.re_modules
        )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            node.attr == 'authority'
            and isinstance(node.ctx, ast.Load)
            and not (isinstance(node.value, ast.Name) and node.value.id == 'self')
        ):
            self.add(AUTHORITY_READ, node)
        self.generic_visit(node)

    def _matched(self, node: ast.Compare | ast.Call | ast.MatchValue) -> None:
        self.add(FRAME_MATCH, node)
        outer, self._in_match = self._in_match, True
        self.generic_visit(node)
        self._in_match = outer

    def visit_Compare(self, node: ast.Compare) -> None:
        if any(self._mentions_tag(operand) for operand in (node.left, *node.comparators)):
            self._matched(node)
        else:
            self.generic_visit(node)

    def visit_MatchValue(self, node: ast.MatchValue) -> None:
        if self._mentions_tag(node.value):
            self._matched(node)
        else:
            self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = call_name(node.func)
        if (
            name == 'getattr'
            and any(_is_authority(arg) for arg in node.args[1:2])
            and not (isinstance(node.args[0], ast.Name) and node.args[0].id == 'self')
        ):
            self.add(AUTHORITY_READ, node)
        arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
        if (
            name in self.names.detectors
            or (isinstance(node.func, ast.Attribute) and name in _MATCHING_METHODS and self._mentions_tag(node))
            or (self._is_regex_call(node.func) and any(self._mentions_tag(arg) for arg in arguments))
        ):
            self._matched(node)
        else:
            self.generic_visit(node)


def _scan_tree(path: str, tree: ast.Module) -> dict[Site, int]:
    visitor = _Visitor(path, _ModuleNames(tree, path))
    visitor.visit(tree)
    return visitor.sites


def scan_source_lines(path: str, source: str) -> dict[Site, int]:
    """The decision sites in one module's `source`, reported under `path`, each with the line it is on."""
    return _scan_tree(path, ast.parse(source, filename=path))


def scan_decision_site_lines(trees: Mapping[str, ast.Module]) -> dict[Site, int]:
    """Every decision site in the `trees` under `ROOTS`, each with the line it is on."""
    return scan_roots(ROOTS, trees, _scan_tree)

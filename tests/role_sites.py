"""Static scan for every place the library builds a system- or developer-voice message.

`tests/test_role_sites.py` compares what `scan_role_sites` finds with its reviewed allowlist.
The scan only parses source files, so it imports no provider SDK.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOTS = (REPO / 'pydantic_ai_slim' / 'pydantic_ai', REPO / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness')

Site = tuple[str, str, str]
"""`(module path relative to the repo, enclosing qualified function name, kind)`."""

SYSTEM_PART = 'system-part'
ROLE_LITERAL = 'role-literal'
SYSTEM_CHANNEL = 'system-channel'
SYSTEM_FRAME = 'system-frame'

_VOICES = frozenset({'system', 'developer'})
_SDK_MESSAGE = re.compile(r'(System|Developer)\w*Message|Message\w*(System|Developer)')
_SYSTEM_CHANNEL_NAMES = frozenset({'system', 'system_instruction'})
_NOT_A_PROMPT = frozenset({'system', 'canonical_system', 'provider_name', 'inline_system'})
"""What a `system=` argument holds when it's the provider's own name rather than a prompt."""
_FRAME_FUNCTIONS = frozenset({'frame', 'wrap', 'open_tag', 'frame_tags'})


def _name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_voice_literal(node: ast.expr) -> bool:
    """Whether the expression can evaluate to `'system'` or `'developer'` (it may be a conditional between them)."""
    return any(isinstance(n, ast.Constant) and n.value in _VOICES for n in ast.walk(node))


def _is_const(node: ast.expr | None, values: frozenset[str]) -> bool:
    return isinstance(node, ast.Constant) and node.value in values


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str) -> None:
        self.path = path
        self.scope: list[str] = []
        self.sites: set[Site] = set()

    def _add(self, kind: str) -> None:
        self.sites.add((self.path, '.'.join(self.scope) or '<module>', kind))

    def _scoped(self, node: ast.AST, name: str) -> None:
        self.scope.append(name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scoped(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scoped(node, node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scoped(node, node.name)

    def visit_Call(self, node: ast.Call) -> None:
        func = _name(node.func)
        if func == 'SystemPromptPart':
            self._add(SYSTEM_PART)
        if func is not None and _SDK_MESSAGE.search(func):
            self._add(ROLE_LITERAL)
        if isinstance(node.func, ast.Name) and func in _VOICES:
            self._add(ROLE_LITERAL)
        if func == 'system_frame':
            self._add(SYSTEM_FRAME)
        if func in _FRAME_FUNCTIONS and node.args:
            first = node.args[0]
            if _name(first) == 'SYSTEM_TAG' or _is_const(first, frozenset({'system'})):
                self._add(SYSTEM_FRAME)
        if func is not None and any(_is_const(arg, _VOICES) for arg in node.args):
            self._add(ROLE_LITERAL)
        for keyword in node.keywords:
            if keyword.arg == 'role' and _is_voice_literal(keyword.value):
                self._add(ROLE_LITERAL)
            if (
                keyword.arg in _SYSTEM_CHANNEL_NAMES
                and _name(keyword.value) not in _NOT_A_PROMPT
                and _name(keyword.value) != 'OMIT'
            ):
                self._add(SYSTEM_CHANNEL)
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values):
            if _is_const(key, frozenset({'role'})) and _is_voice_literal(value):
                self._add(ROLE_LITERAL)
            if _is_const(key, _SYSTEM_CHANNEL_NAMES):
                self._add(SYSTEM_CHANNEL)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Subscript) and _is_const(target.slice, _SYSTEM_CHANNEL_NAMES):
                self._add(SYSTEM_CHANNEL)
            if isinstance(target, ast.Attribute) and target.attr in _SYSTEM_CHANNEL_NAMES:
                self._add(SYSTEM_CHANNEL)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == 'SEALED_SYSTEM_OPEN' and isinstance(node.ctx, ast.Load):
            self._add(SYSTEM_FRAME)


def _python_files() -> Iterator[Path]:
    for root in ROOTS:
        yield from sorted(root.rglob('*.py'))


def scan_source(path: str, source: str) -> set[Site]:
    """The sites in one module's `source`, reported under `path`."""
    visitor = _Visitor(path)
    visitor.visit(ast.parse(source, filename=path))
    return visitor.sites


def scan_role_sites() -> set[Site]:
    """Every site under the library roots, found by parsing their source."""
    sites: set[Site] = set()
    for file in _python_files():
        sites |= scan_source(file.relative_to(REPO).as_posix(), file.read_text())
    return sites

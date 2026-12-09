"""Static scan for every place the library builds a system- or developer-voice message.

`tests/test_role_sites.py` compares what `scan_role_sites` finds with its reviewed allowlist.
The scan only parses source files, so it imports no provider SDK. It finds a `SystemPromptPart(...)` call, an SDK
system or developer message constructor, a `role` keyword or `'role'` dict key whose value is `'system'` or
`'developer'` or is not a string literal at all (a variable could hold either; `'user'` is not a site), the
`system=` and `system_instruction` channels, the ElevenLabs `('agent', 'prompt', 'prompt')` override path, and the
`<system>` frame primitives.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOTS = (REPO / 'pydantic_ai_slim' / 'pydantic_ai', REPO / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness')

Site = tuple[str, str, str]
"""`(module path relative to the repo, enclosing qualified function name, kind)`.

A function with several sites of one kind names its second `function#2`, its third `function#3`, and so on, in source
order, so that adding one more such site to a listed function is a new site rather than a silent repeat. The ordinal
is a position, not the code: a site added before the others shifts them, so `scan_role_site_lines` also gives each
site's line for a reviewer to read the code the reason is about.
"""

SYSTEM_PART = 'system-part'
ROLE_LITERAL = 'role-literal'
SYSTEM_CHANNEL = 'system-channel'
SYSTEM_FRAME = 'system-frame'

_VOICES = frozenset({'system', 'developer'})
_SDK_MESSAGE = re.compile(r'(System|Developer)\w*Message|Message\w*(System|Developer)')
_SYSTEM_CHANNEL_NAMES = frozenset({'system', 'system_instruction'})
_NOT_A_PROMPT = frozenset({'self.system', 'self.canonical_system', 'provider_name', 'OMIT'})
"""The exact `system=` values that hold the provider's own name, or an `OMIT` reset, rather than a prompt."""
_SYSTEM_CHANNEL_PATHS = frozenset({('agent', 'prompt', 'prompt')})
"""Tuple paths that address a system prompt: ElevenLabs' `conversation_config_override.agent.prompt.prompt`."""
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


def _is_literal_string(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _may_be_voice(node: ast.expr) -> bool:
    """Whether a `role` value can be `'system'` or `'developer'`: it names them, or is not a string literal at all.

    A variable, attribute or call could hold either, so it is a site; a literal such as `'user'` is not.
    """
    return _is_voice_literal(node) or not _is_literal_string(node)


def _is_const(node: ast.expr | None, values: frozenset[str]) -> bool:
    return isinstance(node, ast.Constant) and node.value in values


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str) -> None:
        self.path = path
        self.scope: list[str] = []
        self.sites: dict[Site, int] = {}
        self._seen: Counter[Site] = Counter()

    def _add(self, kind: str, node: ast.AST) -> None:
        function = '.'.join(self.scope) or '<module>'
        self._seen[(self.path, function, kind)] += 1
        count = self._seen[(self.path, function, kind)]
        self.sites[(self.path, function if count == 1 else f'{function}#{count}', kind)] = getattr(node, 'lineno', 0)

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
        # One call is one site of each kind, however many of its arguments name the voice.
        kinds: set[str] = set()
        func = _name(node.func)
        # `_FrameworkNote` is a `SystemPromptPart` that `Model.prepare_messages` puts in provider-bound history, and
        # OpenAI's `system_prompt_message` takes its role from the profile, so a call to either speaks in that voice.
        if func in {'SystemPromptPart', '_FrameworkNote'}:
            kinds.add(SYSTEM_PART)
        if func == 'system_prompt_message':
            kinds.add(ROLE_LITERAL)
        if func is not None and _SDK_MESSAGE.search(func):
            kinds.add(ROLE_LITERAL)
        if isinstance(node.func, ast.Name) and func in _VOICES:
            kinds.add(ROLE_LITERAL)
        if func == 'system_frame':
            kinds.add(SYSTEM_FRAME)
        if func in _FRAME_FUNCTIONS and node.args:
            first = node.args[0]
            if _name(first) == 'SYSTEM_TAG' or _is_const(first, frozenset({'system'})):
                kinds.add(SYSTEM_FRAME)
        if func is not None and any(_is_const(arg, _VOICES) for arg in node.args):
            kinds.add(ROLE_LITERAL)
        for keyword in node.keywords:
            if keyword.arg == 'role' and _may_be_voice(keyword.value):
                kinds.add(ROLE_LITERAL)
            if keyword.arg in _SYSTEM_CHANNEL_NAMES and ast.unparse(keyword.value) not in _NOT_A_PROMPT:
                kinds.add(SYSTEM_CHANNEL)
        for kind in sorted(kinds):
            self._add(kind, node)
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values):
            if _is_const(key, frozenset({'role'})) and _may_be_voice(value):
                self._add(ROLE_LITERAL, value)
            if _is_const(key, _SYSTEM_CHANNEL_NAMES):
                self._add(SYSTEM_CHANNEL, node)
        self.generic_visit(node)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if tuple(e.value if isinstance(e, ast.Constant) else None for e in node.elts) in _SYSTEM_CHANNEL_PATHS:
            self._add(SYSTEM_CHANNEL, node)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Subscript) and _is_const(target.slice, _SYSTEM_CHANNEL_NAMES):
                self._add(SYSTEM_CHANNEL, target)
            if isinstance(target, ast.Attribute) and target.attr in _SYSTEM_CHANNEL_NAMES:
                self._add(SYSTEM_CHANNEL, target)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == 'SEALED_SYSTEM_OPEN' and isinstance(node.ctx, ast.Load):
            self._add(SYSTEM_FRAME, node)


def _python_files() -> Iterator[Path]:
    for root in ROOTS:
        yield from sorted(root.rglob('*.py'))


def scan_source_lines(path: str, source: str) -> dict[Site, int]:
    """The sites in one module's `source`, reported under `path`, each with the line it is on."""
    visitor = _Visitor(path)
    visitor.visit(ast.parse(source, filename=path))
    return visitor.sites


def scan_source(path: str, source: str) -> set[Site]:
    """The sites in one module's `source`, reported under `path`."""
    return set(scan_source_lines(path, source))


def scan_role_site_lines() -> dict[Site, int]:
    """Every site under the library roots, found by parsing their source, each with the line it is on."""
    sites: dict[Site, int] = {}
    for file in _python_files():
        sites |= scan_source_lines(file.relative_to(REPO).as_posix(), file.read_text())
    return sites


def scan_role_sites() -> set[Site]:
    """Every site under the library roots, found by parsing their source."""
    return set(scan_role_site_lines())

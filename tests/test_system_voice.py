"""Core's system-voice renderers vouch for every new text they put in the application's voice (#19228).

`system_voice` takes a string literal or `OperatorText`, so text spliced from a tool name, a capability id or a server's
words has to be vouched for, or framed as data, where it's built. The private `SystemPromptPart` subclasses the
renderers mark their notes with take `OperatorText` the same way. These checks keep the renderers on it: a system part
constructed in them from a plain string fails here, wherever it's added. They read constructor calls only: a
`dataclasses.replace(part, content=...)` on a system part, as `_wrapped_system_prompt` does around text that was
already vouched for, isn't checked.

These are unit tests: they parse the renderers' source with `ast`, so no model request and no VCR cassette is involved.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import pydantic_ai
from pydantic_ai._system_voice import system_voice
from pydantic_ai.messages import OperatorText, SystemPromptPart

PACKAGE = Path(pydantic_ai.__file__).parent

COVERED_MODULES = ['models/__init__.py', '_capability_parts.py', '_mcp.py']
"""The renderers `prepare_messages` runs, and MCP sampling's request."""


def _system_part_classes(tree: ast.Module) -> set[str]:
    """`SystemPromptPart` and the private subclasses a module defines."""
    names = {'SystemPromptPart'}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(
            isinstance(base, ast.Name) and base.id in names for base in node.bases
        ):
            names.add(node.name)
    return names


def _called_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _content_argument(call: ast.Call) -> ast.expr | None:
    if call.args:
        return call.args[0]
    return next((keyword.value for keyword in call.keywords if keyword.arg == 'content'), None)


COPY_SITES: set[tuple[str, str, str]] = {
    ('models/__init__.py', '_with_plain_state_statements', 'part.content'),
    ('models/__init__.py', '_state_statements', 'new.content'),
    ('models/__init__.py', '_rendered_capability_part', 'rendering.note.content'),
}
"""The places that retype an existing system part, copying text that was vouched for when it was built: the module,
the function and the attribute the text is copied from."""


class _Constructions(ast.NodeVisitor):
    """Collect each system part a module builds directly with text it doesn't vouch for."""

    def __init__(self, module: str, source: str, classes: set[str]) -> None:
        self.module, self.source, self.classes = module, source, classes
        self.function = ''
        self.found: list[tuple[int, str]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        outer, self.function = self.function, node.name
        self.generic_visit(node)
        self.function = outer

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        name = _called_name(node)
        if name in self.classes and not self._vouched(name, _content_argument(node)):
            segment = ast.get_source_segment(self.source, node)
            self.found.append((node.lineno, f'{self.module}:{node.lineno}: {segment}'))
        self.generic_visit(node)

    def _vouched(self, name: str, content: ast.expr | None) -> bool:
        if isinstance(content, ast.Call):
            # A plain system part is built through `system_voice`, which types its text; a marked subclass vouches
            # inline.
            return name != 'SystemPromptPart' and _called_name(content) == 'OperatorText'
        return content is not None and (self.module, self.function, ast.unparse(content)) in COPY_SITES


def _new_text_constructions(module: str) -> list[str]:
    """The system parts `module` builds with text it doesn't vouch for, including a direct `SystemPromptPart`."""
    source = (PACKAGE / module).read_text()
    tree = ast.parse(source)
    visitor = _Constructions(module, source, _system_part_classes(tree))
    visitor.visit(tree)
    return [text for _, text in sorted(visitor.found)]


@pytest.mark.parametrize('module', COVERED_MODULES)
def test_renderers_build_system_voice_text_through_system_voice(module: str) -> None:
    assert _new_text_constructions(module) == []


def test_the_check_finds_a_direct_construction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / 'renderer.py').write_text(
        'from pydantic_ai import messages\n'
        'from pydantic_ai.messages import SystemPromptPart\n'
        '\n'
        'class _Marked(SystemPromptPart):\n'
        '    pass\n'
        '\n'
        'class _Other(Exception):\n'
        '    pass\n'
        '\n'
        'async def announce(name: str, part: SystemPromptPart, handlers: list):\n'
        '    handlers[0]()\n'
        "    yield SystemPromptPart(f'Use {name}')\n"
        '    yield messages.SystemPromptPart(name)\n'
        '    yield _Marked(content=name)\n'
        '    yield _Marked()\n'
        '    yield _Marked(content=part.content)\n'
        '    yield _Marked(content=OperatorText(name))\n'
        '    yield _Marked(content=str(name))\n'
        '    yield SystemPromptPart(OperatorText(name))\n'
        '    yield SystemPromptPart(part.content)\n'
    )
    monkeypatch.setattr(f'{__name__}.PACKAGE', tmp_path)
    assert _new_text_constructions('renderer.py') == [
        "renderer.py:12: SystemPromptPart(f'Use {name}')",
        'renderer.py:13: messages.SystemPromptPart(name)',
        'renderer.py:14: _Marked(content=name)',
        'renderer.py:15: _Marked()',
        'renderer.py:16: _Marked(content=part.content)',
        'renderer.py:18: _Marked(content=str(name))',
        'renderer.py:19: SystemPromptPart(OperatorText(name))',
        'renderer.py:20: SystemPromptPart(part.content)',
    ]


def test_system_voice_builds_a_system_prompt_part() -> None:
    part = system_voice(OperatorText('Restated.'), scope='request')
    assert part == SystemPromptPart('Restated.', timestamp=part.timestamp, scope='request')
    assert system_voice('Literal.').content == 'Literal.'

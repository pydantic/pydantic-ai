"""Core's system-voice renderers vouch for every new text they put in the application's voice (#19228).

`system_voice` takes a string literal or `OperatorText`, so text spliced from a tool name, a capability id or a server's
words has to be vouched for, or framed as data, where it's built. The private `SystemPromptPart` subclasses the
renderers mark their notes with take `OperatorText` the same way. These checks keep the renderers on it: a system part
built in them from a plain string fails here, wherever it's added.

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


def _vouched(content: ast.expr | None) -> bool:
    """Whether `content` is explicitly `OperatorText(...)`, or copied from an existing system part's `content`."""
    if isinstance(content, ast.Call):
        return _called_name(content) == 'OperatorText'
    # Retyping an existing system part, as `prepare_messages` marks a state statement, copies text that was vouched
    # for when it was built.
    return isinstance(content, ast.Attribute) and content.attr == 'content'


def _new_text_constructions(module: str) -> list[str]:
    """The system parts `module` builds directly with text it doesn't vouch for, and every direct `SystemPromptPart`."""
    source = (PACKAGE / module).read_text()
    tree = ast.parse(source)
    classes = _system_part_classes(tree)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _called_name(node) not in classes:
            continue
        content = _content_argument(node)
        # A plain system part is built through `system_voice`, which types its text; a marked subclass vouches inline.
        if _vouched(content) and not (_called_name(node) == 'SystemPromptPart' and isinstance(content, ast.Call)):
            continue
        found.append((node.lineno, f'{module}:{node.lineno}: {ast.get_source_segment(source, node)}'))
    return [text for _, text in sorted(found)]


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
        'def announce(name: str, part: SystemPromptPart, handlers: list):\n'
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
        'renderer.py:18: _Marked(content=str(name))',
        'renderer.py:19: SystemPromptPart(OperatorText(name))',
    ]


def test_system_voice_builds_a_system_prompt_part() -> None:
    part = system_voice(OperatorText('Restated.'), scope='request')
    assert part == SystemPromptPart('Restated.', timestamp=part.timestamp, scope='request')
    assert system_voice('Literal.').content == 'Literal.'

"""A plugin's one-paragraph description, read from its docstring without running its code."""

import ast
import os
import sys
from functools import lru_cache
from pathlib import Path


def describe(factory: str, path: Path | None) -> str:
    """The first paragraph of the factory class's docstring, else the module's; empty when there is none.

    A module-only factory falls back to the one public `Plugin` subclass the module defines, so a drop-in file
    with only a class docstring still has a description.

    `factory` and `path` are a declaration's: `module:Class`, and the drop-in file if it is one. The source
    is parsed, never imported, so an off or unapproved plugin runs no code to describe itself. A parse is
    cached until the file changes, as `/plugins` is listed on every web UI refresh.
    """
    source = path if path is not None else _source(factory.partition(':')[0])
    if source is None:
        return ''
    try:
        stat = source.stat()
    except OSError:
        return ''
    return _docstring(source, stat.st_mtime_ns, stat.st_size, factory.partition(':')[2])


@lru_cache(maxsize=256)
def _docstring(source: Path, mtime_ns: int, size: int, attr: str) -> str:
    """The description in `source` as it was at `mtime_ns` and `size`, which only key the cache."""
    try:
        tree = ast.parse(source.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return ''
    if attr:
        owner = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == attr), None)
        doc = (ast.get_docstring(owner) if owner else None) or ast.get_docstring(tree)
    else:
        plugins = [node for node in _plugin_classes(tree) if not node.name.startswith('_')]
        doc = ast.get_docstring(tree) or (ast.get_docstring(plugins[0]) if len(plugins) == 1 else None)
    text = ' '.join((doc or '').split('\n\n')[0].split()).replace('`', '')
    return ''.join(char for char in text if char.isprintable())


def _plugin_classes(tree: ast.Module) -> list[ast.ClassDef]:
    """The classes `tree` defines that subclass `Plugin`, directly, under an alias, or through one of its own.

    A subclass of an imported `Plugin` subclass isn't recognised, so such a module-only plugin shows no description.
    """
    names = {'Plugin'} | {
        alias.asname
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == 'Plugin' and alias.asname
    }
    found: list[ast.ClassDef] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(_base_name(base) in names for base in node.bases):
            names.add(node.name)
            found.append(node)
    return found


def _base_name(base: ast.expr) -> str | None:
    """The name a base class is spelled with: `Plugin` for `Plugin`, `Plugin[Settings]` and `plugins.Plugin`."""
    if isinstance(base, ast.Subscript):
        base = base.value
    if isinstance(base, ast.Attribute):
        return base.attr
    return base.id if isinstance(base, ast.Name) else None


def _source(module: str) -> Path | None:
    """The source file of `module` on the import path, as the import system would find it."""
    # Only inspect ordinary source files. Import finders may execute parent packages or custom loaders.
    # Zip imports and custom import hooks deliberately get no description.
    # `os.path` rather than `Path`: listing plugins walks this for each one on every web UI refresh.
    relative = os.path.join(*module.split('.'))
    for directory in sys.path:
        candidate = os.path.join(directory, relative)
        for source in (os.path.join(candidate, '__init__.py'), f'{candidate}.py'):
            if os.path.isfile(source):
                return Path(source)
    return None

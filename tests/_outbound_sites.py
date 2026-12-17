"""Read the source trees for the calls that open an outbound connection, shared by the outbound-site guards.

`test_download_guard.py` and `test_egress_guard.py` both parse the package sources and resolve each call's target
through the module's imports. `parse` caches the trees, so a process that runs both guards parses each file once.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent

_HTTPX_CONVENIENCE_CALLS = ('get', 'post', 'put', 'patch', 'delete', 'head', 'options', 'request', 'stream')

GUARDED_HTTP_CLIENTS = frozenset(
    {
        'httpx2.AsyncClient',
        'httpx2.Client',
        'httpx2.AsyncHTTPTransport',
        'httpx2.HTTPTransport',
        *(f'httpx2.{fn}' for fn in _HTTPX_CONVENIENCE_CALLS),
        'httpx.AsyncClient',
        'httpx.Client',
        'httpx.AsyncHTTPTransport',
        'httpx.HTTPTransport',
        *(f'httpx.{fn}' for fn in _HTTPX_CONVENIENCE_CALLS),
        'httpcore2.AsyncConnectionPool',
        'httpcore2.ConnectionPool',
        'httpcore2.AsyncHTTPProxy',
        'httpcore2.HTTPProxy',
        'httpcore2.AsyncSOCKSProxy',
        'httpcore2.SOCKSProxy',
        'urllib.request.urlopen',
        'urllib.request.urlretrieve',
        'aiohttp.ClientSession',
        'pydantic_ai._http.create_async_httpx2_client',
        'pydantic_ai.models.create_async_httpx2_client',
        'pydantic_ai.models.create_async_http_client',
        'pydantic_ai.models.cached_async_http_client',
    }
)
"""Calls that open an outbound HTTP connection, build an HTTP client, or construct a transport that does."""


@cache
def parse(path: Path) -> ast.Module:
    """The module at `path`, parsed once per process."""
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def resolve_relative_module(package_parts: tuple[str, ...], level: int, module: str | None) -> str:
    """Resolve a `from ..sub import name` target against `package_parts`."""
    anchor = package_parts[: len(package_parts) - level + 1]
    return '.'.join([*anchor, *(module.split('.') if module else [])])


def imported_names(tree: ast.Module, package_parts: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
    """Map every bound name to the dotted path it stands for, including relative `from ._http import ...` imports."""
    modules: dict[str, str] = {}
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                # `import urllib.request` binds `urllib`, while `import x as y` binds `y` to the whole path.
                target = alias.name if alias.asname else alias.name.split('.')[0]
                modules[alias.asname or target] = target
        elif isinstance(node, ast.ImportFrom):
            base = (
                resolve_relative_module(package_parts, node.level, node.module) if node.level else (node.module or '')
            )
            for alias in node.names:
                names[alias.asname or alias.name] = f'{base}.{alias.name}'
    return modules, names


def dotted(node: ast.AST, modules: dict[str, str], names: dict[str, str]) -> str | None:
    """The dotted path a call's target names, following the module's imports, or `None` when it isn't a name."""
    attributes: list[str] = []
    while isinstance(node, ast.Attribute):
        attributes.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    root = names.get(node.id) or modules.get(node.id, node.id)
    return '.'.join([root, *reversed(attributes)])

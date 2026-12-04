"""Guard that URL downloads from model or client input go through `safe_download` (#16134).

`THREAT_MODEL.md` promises that local downloads use `safe_download`. This test
keeps that promise enforceable: a new module that creates an `httpx`/`httpx2`
client or calls a module-level HTTP verb must be added to the reviewed allowlist
below. Provider and model adapters talk to their own endpoints; the other entries
are the shared client factory, the safe downloader, the fixed UI SDK URL and the
fixed-endpoint harness tools/services.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from pydantic_ai.common_tools.web_fetch import WebFetchLocalTool, web_fetch_tool

REPO_ROOT = Path(__file__).parents[1]
SOURCE_ROOTS = (
    REPO_ROOT / 'pydantic_ai_slim' / 'pydantic_ai',
    REPO_ROOT / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness',
)

# Provider/model adapters fetch from their own, reviewed endpoints. The exact
# files below are the shared client factory and safe downloader, the fixed UI
# SDK URL, retry transports, and fixed-endpoint harness tools/services.
ALLOWED_PREFIXES = (
    'pydantic_ai_slim/pydantic_ai/models/',
    'pydantic_ai_slim/pydantic_ai/providers/',
)
ALLOWED_FILES = {
    'pydantic_ai_slim/pydantic_ai/_http.py',
    'pydantic_ai_slim/pydantic_ai/_ssrf.py',
    'pydantic_ai_slim/pydantic_ai/retries.py',
    'pydantic_ai_slim/pydantic_ai/ui/_web/app.py',
    'src/pydantic_ai_harness/pydantic_ai_harness/keenable/_toolset.py',
    'src/pydantic_ai_harness/pydantic_ai_harness/pydantic_ai_docs/_toolset.py',
    'src/pydantic_ai_harness/pydantic_ai_harness/media/_s3.py',
    'src/pydantic_ai_harness/pydantic_ai_harness/localstack/_toolset.py',
    'src/pydantic_ai_harness/pydantic_ai_harness/localstack/_container.py',
}

_HTTP_MODULES = {'httpx', 'httpx2'}
_HTTP_CALLS = {'get', 'stream', 'request', 'send', 'post', 'put', 'patch', 'delete', 'head', 'options'}
_CLIENT_CLASSES = {'Client', 'AsyncClient'}
_FACTORY_CALLS = {'create_async_httpx2_client', 'create_async_http_client'}


def _is_allowed(relative_path: str) -> bool:
    return relative_path in ALLOWED_FILES or relative_path.startswith(ALLOWED_PREFIXES)


def _http_names(tree: ast.AST) -> tuple[dict[str, str], set[str]]:
    """Map local names to the `httpx`/`httpx2` symbols they refer to, and collect factory aliases."""
    http_names: dict[str, str] = {}
    factory_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _HTTP_MODULES:
                    http_names[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.module in _HTTP_MODULES:
                for alias in node.names:
                    if alias.name in _HTTP_CALLS | _CLIENT_CLASSES:
                        http_names[alias.asname or alias.name] = f'{node.module}.{alias.name}'
            for alias in node.names:
                # The factory names are specific enough to match regardless of the module,
                # which also covers relative imports such as `from ._http import ... as make`.
                if alias.name in _FACTORY_CALLS:
                    factory_names.add(alias.asname or alias.name)
    return http_names, factory_names


def _violations(path: Path, relative_path: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    http_names, factory_names = _http_names(tree)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in _FACTORY_CALLS or func.id in factory_names:
                violations.append(f'{relative_path}:{node.lineno}: {func.id}()')
            elif func.id in http_names and http_names[func.id].rsplit('.', 1)[-1] in _HTTP_CALLS | _CLIENT_CLASSES:
                violations.append(f'{relative_path}:{node.lineno}: {http_names[func.id]}()')
        elif isinstance(func, ast.Attribute):
            if func.attr in _FACTORY_CALLS:
                violations.append(f'{relative_path}:{node.lineno}: ...{func.attr}()')
            elif (
                func.attr in _HTTP_CALLS | _CLIENT_CLASSES
                and isinstance(func.value, ast.Name)
                and func.value.id in http_names
            ):
                violations.append(f'{relative_path}:{node.lineno}: {http_names[func.value.id]}.{func.attr}()')
    return violations


def test_http_access_is_limited_to_reviewed_modules() -> None:
    violations: list[str] = []
    for root in SOURCE_ROOTS:
        for path in sorted(root.rglob('*.py')):
            relative_path = path.relative_to(REPO_ROOT).as_posix()
            if not _is_allowed(relative_path):
                violations.extend(_violations(path, relative_path))

    assert not violations, (
        'HTTP clients and direct HTTP calls must go through `safe_download`/`download_item` '
        'or be added to the reviewed allowlist in this test:\n' + '\n'.join(violations)
    )


def test_web_fetch_tool_defaults_to_no_local_urls() -> None:
    tool = web_fetch_tool()
    tool_impl = getattr(tool.function, '__self__', None)
    assert isinstance(tool_impl, WebFetchLocalTool)
    assert tool_impl.allow_local_urls is False


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        pytest.param('import httpx\nhttpx.get("https://example.com")\n', 'httpx.get()', id='module-get'),
        pytest.param('import httpx2\nhttpx2.post("https://example.com")\n', 'httpx2.post()', id='module-post'),
        pytest.param('from httpx import head\nhead("https://example.com")\n', 'httpx.head()', id='direct-head'),
        pytest.param(
            'from httpx2 import stream\nstream("https://example.com")\n', 'httpx2.stream()', id='direct-stream'
        ),
        pytest.param('from httpx2 import AsyncClient\nAsyncClient()\n', 'httpx2.AsyncClient()', id='direct-client'),
        pytest.param(
            'from ._http import create_async_httpx2_client as make_client\nmake_client()\n',
            'make_client()',
            id='relative-factory-alias',
        ),
        pytest.param(
            'from pydantic_ai.models import create_async_http_client as make_client\nmake_client()\n',
            'make_client()',
            id='absolute-factory-alias',
        ),
    ],
)
def test_guard_detects_direct_http_access(tmp_path: Path, source: str, expected: str) -> None:
    path = tmp_path / 'unallowlisted.py'
    path.write_text(source, encoding='utf-8')

    violations = [violation.split(': ', 1)[1] for violation in _violations(path, 'unallowlisted.py')]

    assert expected in violations

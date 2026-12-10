"""Outbound-path assurance: every HTTP client and browser launch stays an accounted-for site.

An agent's outbound connections are only as controllable as the places that create them. A new `httpx2.AsyncClient`
somewhere in the tree silently opts that path out of [`Egress`][pydantic_ai.capabilities.Egress], and a new browser
launch bypasses the proxy every other launch uses, so each site has to be reviewed rather than discovered by a
reviewer months later. This module fails on one that isn't.

Nothing here mocks a provider: it reads the source, and the two runtime checks pin the defaults a `FileUrl` download
and `web_fetch_tool()` start from.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import httpx2
import pytest

import pydantic_ai.models
from pydantic_ai.messages import ImageUrl
from pydantic_ai.models import (
    _open_request_download_budget,  # pyright: ignore[reportPrivateUsage]
    download_item,
)

from .conftest import try_import

REPO_ROOT = Path(__file__).parent.parent
SOURCE_ROOTS = {
    'pydantic_ai': REPO_ROOT / 'pydantic_ai_slim' / 'pydantic_ai',
    'pydantic_ai_harness': REPO_ROOT / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness',
}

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

GUARDED_BROWSER_LAUNCHES = ('launch_chrome', '.chromium.launch')
"""Calls that start a browser process, matched on the end of their dotted name."""

REVIEWED_HTTP_CLIENT_SITES: dict[str, str] = {
    'pydantic_ai/_http.py': '`create_async_httpx2_client` is the factory, and the one place `proxy=` is applied.',
    'pydantic_ai/_ssrf.py': '`safe_download` resolves `Egress` and passes `proxy=` to `create_async_httpx2_client`.',
    'pydantic_ai/_version_check.py': 'The update check fetches a fixed endpoint, not a model or client URL.',
    'pydantic_ai/providers/openai_codex.py': 'Model provider client; opts in explicitly via `http_client=`.',
    'pydantic_ai_harness/_json_api.py': (
        "API client of `FirecrawlSearch` and `KeenableSearch`: the base URL is the developer's, and the caller "
        'routes it with `http_client=`.'
    ),
    'pydantic_ai/models/__init__.py': (
        '`create_async_http_client` serves SDKs that still take a legacy `httpx.AsyncClient`, which has no proxy '
        "plumbing of ours: it is the caller's client to configure."
    ),
    'pydantic_ai/providers/_github_copilot_oauth.py': (
        'An ephemeral client for GitHub device-flow tokens. It carries an OAuth request rather than a URL from a '
        'model or client, and it already uses the injected `http_client` when the provider has one.'
    ),
    'pydantic_ai/providers/_oauth_provider.py': (
        'Provider and OAuth refresh client; model providers opt into proxy routing explicitly via '
        '`http_client=create_async_httpx2_client(proxy=...)`.'
    ),
    'pydantic_ai/providers/_openai_compatible.py': 'Model provider client; opts in explicitly via `http_client=`.',
    'pydantic_ai/providers/anthropic.py': 'Model provider client; opts in explicitly via `http_client=`.',
    'pydantic_ai/providers/cloudflare.py': 'Model provider client; opts in explicitly via `http_client=`.',
    'pydantic_ai/providers/cohere.py': 'Legacy `httpx` model provider client; caller configures `http_client=`.',
    'pydantic_ai/providers/elevenlabs.py': 'Model provider client; opts in explicitly via `http_client=`.',
    'pydantic_ai/providers/github.py': 'Legacy `httpx` model provider client; caller configures `http_client=`.',
    'pydantic_ai/providers/google.py': 'Model provider client; opts in explicitly via `http_client=`.',
    'pydantic_ai/providers/groq.py': 'Legacy `httpx` model provider client; caller configures `http_client=`.',
    'pydantic_ai/providers/mistral.py': 'Model provider client; opts in explicitly via `http_client=`.',
    'pydantic_ai/providers/system_one.py': 'Model provider client; opts in explicitly via `http_client=`.',
    'pydantic_ai/providers/typesafe.py': 'Model provider client; opts in explicitly via `http_client=`.',
    'pydantic_ai/retries.py': (
        'Retrying transport wrappers (`AsyncHTTPX2TenacityTransport`, `HTTPX2TenacityTransport`, and legacy `httpx` '
        'equivalents), configured explicitly by the caller.'
    ),
    'pydantic_ai/ui/_web/app.py': 'The web UI fetches its own static assets from its own base URL, not a model URL.',
    'pydantic_ai_harness/localstack/_container.py': 'Polls the LocalStack container this process started on loopback.',
    'pydantic_ai_harness/localstack/_toolset.py': 'Reads the health endpoint of the LocalStack the tool targets.',
    'pydantic_ai_harness/media/_s3.py': 'Talks to the S3 endpoint the media store was configured with.',
    'pydantic_ai_harness/pydantic_ai_docs/_toolset.py': 'Reads the installed Pydantic AI docs from their published URL.',
}

REVIEWED_BROWSER_LAUNCH_SITES: dict[str, str] = {
    'pydantic_ai_harness/cdp_browser/_client.py': '`CDPBrowser` passes `proxied_chromium_args` in as `extra_args`.',
    'pydantic_ai_harness/cdp_browser/_toolset.py': '`CDPBrowser` launches Chrome with `proxied_chromium_args`.',
    'pydantic_ai_harness/playwright/_toolset.py': '`PlaywrightBrowserSession` launches Chromium with `proxied_chromium_args`.',
}

with try_import() as web_fetch_imports_successful:
    from pydantic_ai.common_tools.web_fetch import WebFetchLocalTool, web_fetch_tool


def _resolve_relative_module(package_parts: tuple[str, ...], level: int, module: str | None) -> str:
    """Resolve a `from ..sub import name` target against `package_parts`."""
    anchor = package_parts[: len(package_parts) - level + 1]
    return '.'.join([*anchor, *(module.split('.') if module else [])])


def _imported_names(tree: ast.Module, package_parts: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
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
                _resolve_relative_module(package_parts, node.level, node.module) if node.level else (node.module or '')
            )
            for alias in node.names:
                names[alias.asname or alias.name] = f'{base}.{alias.name}'
    return modules, names


def _dotted(node: ast.AST, modules: dict[str, str], names: dict[str, str]) -> str | None:
    """The dotted path a call's target names, following the module's imports, or `None` when it isn't a name."""
    attributes: list[str] = []
    while isinstance(node, ast.Attribute):
        attributes.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    root = names.get(node.id) or modules.get(node.id, node.id)
    return '.'.join([root, *reversed(attributes)])


def _calls(path: Path, package_parts: tuple[str, ...]) -> set[str]:
    """Every dotted name this module calls."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    modules, names = _imported_names(tree, package_parts)
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            dotted = _dotted(node.func, modules, names)
            if dotted is not None:
                called.add(dotted)
    return called


def _sites() -> dict[str, set[str]]:
    """Every call the two source trees make, keyed by the file that makes it, relative to its source root."""
    sites: dict[str, set[str]] = {}
    for package, root in SOURCE_ROOTS.items():
        for path in sorted(root.rglob('*.py')):
            rel = path.relative_to(root)
            sites[f'{package}/{rel.as_posix()}'] = _calls(path, (package, *rel.parent.parts))
    return sites


def _guarded_http_sites() -> dict[str, set[str]]:
    return {path: called & GUARDED_HTTP_CLIENTS for path, called in _sites().items() if called & GUARDED_HTTP_CLIENTS}


def _guarded_browser_sites() -> dict[str, set[str]]:
    launches = {
        path: {call for call in called if call.endswith(GUARDED_BROWSER_LAUNCHES)} for path, called in _sites().items()
    }
    return {path: found for path, found in launches.items() if found}


def test_no_unreviewed_http_client_is_created() -> None:
    """A client is created only where its egress behavior was reviewed, and the review is not stale."""
    found = _guarded_http_sites()
    unreviewed = sorted(found.keys() - REVIEWED_HTTP_CLIENT_SITES.keys())
    assert not unreviewed, (
        f'{unreviewed} create an outbound HTTP client without a reviewed egress decision. '
        'Build it with `create_async_httpx2_client(proxy=...)`, or add it to `REVIEWED_HTTP_CLIENT_SITES` with why.'
    )
    stale = sorted(REVIEWED_HTTP_CLIENT_SITES.keys() - found.keys())
    assert not stale, (
        f'{stale} no longer create an outbound HTTP client; remove their `REVIEWED_HTTP_CLIENT_SITES` entries.'
    )


def test_no_unreviewed_browser_is_launched() -> None:
    """A browser starts only where its launch args were reviewed, and the review is not stale."""
    found = _guarded_browser_sites()
    unreviewed = sorted(found.keys() - REVIEWED_BROWSER_LAUNCH_SITES.keys())
    assert not unreviewed, (
        f'{unreviewed} launch a browser without a reviewed egress decision. '
        'Pass `proxied_chromium_args` to it, or add it to `REVIEWED_BROWSER_LAUNCH_SITES` with why.'
    )
    stale = sorted(REVIEWED_BROWSER_LAUNCH_SITES.keys() - found.keys())
    assert not stale, f'{stale} no longer launch a browser; remove their `REVIEWED_BROWSER_LAUNCH_SITES` entries.'


@pytest.mark.skipif(not web_fetch_imports_successful(), reason='web-fetch not installed')
def test_the_bundled_web_fetch_tool_refuses_local_urls_by_default() -> None:
    """The default matters: the model picks the URL, so reaching this machine's network is opt-in."""
    local = web_fetch_tool().function
    assert inspect.ismethod(local)
    assert isinstance(local.__self__, WebFetchLocalTool)
    assert local.__self__.allow_local_urls is False


async def test_a_file_url_download_refuses_local_urls_unless_opted_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `FileUrl` reaches `safe_download` with `allow_local=False` unless its `force_download` asks for local."""
    allow_local_calls: list[bool] = []

    async def record(url: str, **kwargs: object) -> httpx2.Response:
        allow_local_calls.append(kwargs['allow_local'] is True)
        return httpx2.Response(
            200,
            content=b'downloaded',
            headers={'content-type': 'text/plain'},
            request=httpx2.Request('GET', url),
        )

    monkeypatch.setattr(pydantic_ai.models, 'safe_download', record)

    with _open_request_download_budget():
        await download_item(ImageUrl(url='http://example.com/a.txt', media_type='text/plain'), data_format='text')
    with _open_request_download_budget():
        await download_item(
            ImageUrl(url='http://example.com/a.txt', media_type='text/plain', force_download='allow-local'),
            data_format='text',
        )

    assert allow_local_calls == [False, True]


def test_relative_imports_and_module_convenience_calls_are_resolved(tmp_path: Path) -> None:
    """Relative `from .._http` / `from .. import _http` / `from . import _http` and `httpx2.get` calls are detected."""
    direct_sample = tmp_path / 'direct.py'
    direct_sample.write_text(
        'import httpx2\n'
        'from .._http import create_async_httpx2_client\n'
        'create_async_httpx2_client()\n'
        "httpx2.get('https://example.com')\n",
        encoding='utf-8',
    )
    assert _calls(direct_sample, ('pydantic_ai', 'tools')) & GUARDED_HTTP_CLIENTS == {
        'pydantic_ai._http.create_async_httpx2_client',
        'httpx2.get',
    }

    parent_mod_sample = tmp_path / 'parent_mod.py'
    parent_mod_sample.write_text(
        'from .. import _http\n_http.create_async_httpx2_client()\n',
        encoding='utf-8',
    )
    assert _calls(parent_mod_sample, ('pydantic_ai', 'tools')) & GUARDED_HTTP_CLIENTS == {
        'pydantic_ai._http.create_async_httpx2_client',
    }

    sibling_mod_sample = tmp_path / 'sibling_mod.py'
    sibling_mod_sample.write_text(
        'from . import _http\n_http.create_async_httpx2_client()\n',
        encoding='utf-8',
    )
    assert _calls(sibling_mod_sample, ('pydantic_ai',)) & GUARDED_HTTP_CLIENTS == {
        'pydantic_ai._http.create_async_httpx2_client',
    }

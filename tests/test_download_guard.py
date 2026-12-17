"""Download-path assurance: every outbound HTTP client construction site is reviewed.

A new `httpx2.AsyncClient` in `pydantic_ai` or `pydantic_ai_harness` opens a connection that skips `safe_download`'s
checks, so each site has to be reviewed rather than discovered by a reviewer months later. This module fails on one
that isn't. Other packages in the repository are outside it.

It keys on where clients are built, so a `.get` on a client a caller injects through `http_client=` is outside it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ._outbound_sites import GUARDED_HTTP_CLIENTS, REPO_ROOT, dotted, imported_names, parse

SOURCE_ROOTS = {
    'pydantic_ai': REPO_ROOT / 'pydantic_ai_slim' / 'pydantic_ai',
    'pydantic_ai_harness': REPO_ROOT / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness',
}

REVIEWED_HTTP_CLIENT_SITES: dict[str, str] = {
    'pydantic_ai/_http.py': '`create_async_httpx2_client` is the factory every reviewed client is built with.',
    'pydantic_ai/_egress.py': (
        '`safe_download` under `Egress` builds its client here, on a transport that only the configured proxy '
        'reaches; it validates every hop like the direct client does.'
    ),
    'pydantic_ai/_ssrf.py': '`safe_download` builds its client with `create_async_httpx2_client` and validates every hop.',
    'pydantic_ai/_version_check.py': 'The update check fetches a fixed endpoint, not a model or client URL.',
    'pydantic_ai/providers/openai_codex.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai_harness/_json_api.py': (
        "API client of `FirecrawlSearch` and `KeenableSearch`: the base URL is the developer's, and the caller "
        'routes it with `http_client=`.'
    ),
    'pydantic_ai/models/__init__.py': (
        '`create_async_http_client` serves SDKs that still take a legacy `httpx.AsyncClient`: '
        "it is the caller's client to configure."
    ),
    'pydantic_ai/providers/_github_copilot_oauth.py': (
        'An ephemeral client for GitHub device-flow tokens. It carries an OAuth request rather than a URL from a '
        'model or client, and it already uses the injected `http_client` when the provider has one.'
    ),
    'pydantic_ai/providers/_oauth_provider.py': (
        'Provider and OAuth refresh client; the caller supplies `http_client=`.'
    ),
    'pydantic_ai/providers/_openai_compatible.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/anthropic.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/cloudflare.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/cohere.py': 'Legacy `httpx` model provider client; caller configures `http_client=`.',
    'pydantic_ai/providers/elevenlabs.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/github.py': 'Legacy `httpx` model provider client; caller configures `http_client=`.',
    'pydantic_ai/providers/google.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/groq.py': 'Legacy `httpx` model provider client; caller configures `http_client=`.',
    'pydantic_ai/providers/mistral.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/system_one.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/typesafe.py': 'Model provider client; the caller supplies `http_client=`.',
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


def _calls(path: Path, package_parts: tuple[str, ...]) -> set[str]:
    """Every dotted name this module calls."""
    tree = parse(path)
    modules, names = imported_names(tree, package_parts)
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = dotted(node.func, modules, names)
            if target is not None:
                called.add(target)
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


@pytest.fixture(scope='module')
def guarded_http_sites() -> dict[str, set[str]]:
    """Scanned once per module, as fixture setup, so the per-test budget counts only the comparisons."""
    return _guarded_http_sites()


def test_no_unreviewed_http_client_is_created(guarded_http_sites: dict[str, set[str]]) -> None:
    """A client is created only where its download behavior was reviewed, and the review is not stale."""
    found = guarded_http_sites
    unreviewed = sorted(found.keys() - REVIEWED_HTTP_CLIENT_SITES.keys())
    assert not unreviewed, (
        f'{unreviewed} create an outbound HTTP client without a reviewed decision. '
        'Route the download through `safe_download`, or add it to `REVIEWED_HTTP_CLIENT_SITES` with why.'
    )
    stale = sorted(REVIEWED_HTTP_CLIENT_SITES.keys() - found.keys())
    assert not stale, (
        f'{stale} no longer create an outbound HTTP client; remove their `REVIEWED_HTTP_CLIENT_SITES` entries.'
    )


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

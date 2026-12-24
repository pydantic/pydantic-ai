"""Download-path assurance: every outbound HTTP client construction site is reviewed.

A new `httpx2.AsyncClient` in `pydantic_ai` or `pydantic_ai_harness` opens a connection that skips `safe_download`'s
checks, so each site has to be reviewed rather than discovered by a reviewer months later. This module fails on one
that isn't. Other packages in the repository are outside it.

It keys on where clients are built, so a `.get` on a client a caller injects through `http_client=` is outside it.

The guard scans local source text with `ast` and makes no provider request, so its tests are unit tests rather than
VCR tests.
"""

from __future__ import annotations

import ast
import sys
import unicodedata
from pathlib import Path

import pytest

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

REVIEWED_HTTP_CLIENT_SITES: dict[str, str] = {
    'pydantic_ai/_http.py': '`create_async_httpx2_client` is the factory every reviewed client is built with.',
    'pydantic_ai/_ssrf.py': '`safe_download` builds its client with `create_async_httpx2_client` and validates every hop.',
    'pydantic_ai/_version_check.py': 'The update check fetches a fixed endpoint, not a model or client URL.',
    'pydantic_ai/providers/openai_codex.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai_harness/_json_api.py': (
        "API client of `FirecrawlSearch` and `KeenableSearch`: the base URL is the developer's, and the caller "
        'routes it with `http_client=`.'
    ),
    'pydantic_ai_harness/agent37_sandbox/_api.py': (
        'Agent37 control and exec requests use fixed HTTPS hosts, validated instance ID path segments, and disabled '
        'redirects. Applications can supply their own client with `http_client=`.'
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
    'pydantic_ai/providers/claude_agent.py': (
        'The Anthropic SDK client over an in-process transport that hands each request to a local Claude Code '
        'process; it opens no network connection of its own.'
    ),
    'pydantic_ai/providers/cloudflare.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/cohere.py': 'Legacy `httpx` model provider client; caller configures `http_client=`.',
    'pydantic_ai/providers/deepgram.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/elevenlabs.py': 'Model provider client; the caller supplies `http_client=`.',
    'pydantic_ai/providers/fishaudio.py': 'Model provider client; the caller supplies `http_client=`.',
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


def _calls(path: Path, package_parts: tuple[str, ...], source: str | None = None) -> set[str]:
    """Every dotted name this module calls, optionally using an already-read `source`."""
    # Python's parser NFKC-normalizes identifiers before building the AST, so a fullwidth spelling of a guarded
    # name resolves to its ASCII form. Normalizing the whole source here would also rewrite string literals.
    tree = ast.parse(source if source is not None else path.read_text(encoding='utf-8'), filename=str(path))
    modules, names = _imported_names(tree, package_parts)
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            dotted = _dotted(node.func, modules, names)
            if dotted is not None:
                called.add(dotted)
    return called


def _guarded_http_sites() -> dict[str, set[str]]:
    """Every call in `GUARDED_HTTP_CLIENTS`, keyed by the file that makes it, relative to its source root.

    Files whose text cannot spell out any name a guarded call is built from are skipped before parsing; they
    cannot contribute a guarded site. `_calls()` resolves a guarded name only through an import binding or an
    unimported root, so the name's top-level root — or, for a package we scan, its final component, whose
    package prefix a relative import can hide — is literal in the text: in an import statement or in the call,
    as its attribute or unimported root. Python also NFKC-normalizes identifiers, so a non-ASCII spelling of a
    guarded name can resolve to a guarded call; normalize non-ASCII sources before giving up. A call built
    dynamically (`getattr`, `importlib`, `exec`) spells out no guarded name and is outside `_calls()`'s
    resolution too, so this filter does not change whether it is found. A change to `_calls()` that follows
    another binding form must re-check the text hints below.
    """
    # Drop a hint that contains another hint (`httpx2` contains `httpx`): a text matching it matches the shorter hint too.
    text_hints = {
        name.rsplit('.', 1)[-1] if name.split('.')[0] in SOURCE_ROOTS else name.split('.')[0]
        for name in GUARDED_HTTP_CLIENTS
    }
    text_hints = frozenset(
        hint for hint in text_hints if not any(other in hint for other in text_hints if other != hint)
    )
    sites: dict[str, set[str]] = {}
    for package, root in SOURCE_ROOTS.items():
        for path in sorted(root.rglob('*.py')):
            source = path.read_text(encoding='utf-8')
            texts = (source,) if source.isascii() else (source, unicodedata.normalize('NFKC', source))
            if not any(hint in text for text in texts for hint in text_hints):
                continue
            rel = path.relative_to(root)
            guarded = _calls(path, (package, *rel.parent.parts), source) & GUARDED_HTTP_CLIENTS
            if guarded:
                sites[f'{package}/{rel.as_posix()}'] = guarded
    return sites


def test_no_unreviewed_http_client_is_created() -> None:
    """A client is created only where its download behavior was reviewed, and the review is not stale."""
    found = _guarded_http_sites()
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


def test_guard_prefilter_admits_every_guarded_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every guarded client has an import spelling the scan admits and the resolver finds."""
    source_root = tmp_path / 'pydantic_ai'
    source_root.mkdir()
    sample = source_root / 'sample.py'
    monkeypatch.setattr(sys.modules[__name__], 'SOURCE_ROOTS', {'pydantic_ai': source_root})
    for guarded in sorted(GUARDED_HTTP_CLIENTS):
        module = guarded.rsplit('.', 1)[0]
        sample.write_text(f'import {module}\n{guarded}()\n', encoding='utf-8')
        assert _guarded_http_sites() == {'pydantic_ai/sample.py': {guarded}}, guarded


@pytest.mark.parametrize(
    ('source', 'rel', 'guarded'),
    [
        ('import httpx2 as h\nh.AsyncClient()\n', 'sample.py', 'httpx2.AsyncClient'),
        ('from httpx2 import AsyncClient as Client\nClient()\n', 'sample.py', 'httpx2.AsyncClient'),
        ('httpx2.AsyncClient()\n', 'sample.py', 'httpx2.AsyncClient'),
        (
            'from .._http import create_async_httpx2_client as make_client\nmake_client()\n',
            'tools/sample.py',
            'pydantic_ai._http.create_async_httpx2_client',
        ),
        (
            'from ..models import create_async_http_client as make\nmake()\n',
            'providers/sample.py',
            'pydantic_ai.models.create_async_http_client',
        ),
        (
            'from . import _http\n_http.create_async_httpx2_client()\n',
            'sample.py',
            'pydantic_ai._http.create_async_httpx2_client',
        ),
        (
            'def make():\n    from httpcore2 import AsyncConnectionPool as Pool\n    return Pool()\n',
            'sample.py',
            'httpcore2.AsyncConnectionPool',
        ),
        ('AsyncClient()\nfrom httpx2 import AsyncClient\n', 'sample.py', 'httpx2.AsyncClient'),
        ('import ｈｔｔｐｘ２\nｈｔｔｐｘ２.AsyncClient()\n', 'sample.py', 'httpx2.AsyncClient'),
    ],
)
def test_guard_prefilter_keeps_guarded_call_forms(
    source: str, rel: str, guarded: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Aliased, relative, late, unimported and NFKC-normalized forms pass the filter and resolve."""
    source_root = tmp_path / 'pydantic_ai'
    sample = source_root / rel
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text(source, encoding='utf-8')
    monkeypatch.setattr(sys.modules[__name__], 'SOURCE_ROOTS', {'pydantic_ai': source_root})
    assert _guarded_http_sites() == {f'pydantic_ai/{rel}': {guarded}}


@pytest.mark.parametrize(
    'source',
    [
        'from httpx2 import *\nAsyncClient()\n',
        'from pydantic_ai._http import *\ncreate_async_httpx2_client()\n',
        "import importlib\nimportlib.import_module('httpx2').AsyncClient()\n",
        "import httpx2\ngetattr(httpx2, 'AsyncClient')()\n",
        'import httpx2\nClient = httpx2.AsyncClient\nClient()\n',
    ],
)
def test_guard_scan_still_parses_forms_the_resolver_cannot_follow(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Star, dynamic and assignment forms are still parsed, so the filter loses no coverage the resolver had.

    Parsing is observable at the scan level only as a syntax error surfacing instead of the file being skipped.
    """
    source_root = tmp_path / 'pydantic_ai'
    source_root.mkdir()
    (source_root / 'sample.py').write_text(f'{source}def broken(:\n', encoding='utf-8')
    monkeypatch.setattr(sys.modules[__name__], 'SOURCE_ROOTS', {'pydantic_ai': source_root})
    with pytest.raises(SyntaxError):
        _guarded_http_sites()


def test_guard_scan_skips_files_that_cannot_name_a_guarded_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file whose text names no guarded client is not parsed, so its syntax error never surfaces."""
    source_root = tmp_path / 'pydantic_ai'
    source_root.mkdir()
    (source_root / 'unrelated.py').write_text('VALUE = (\n', encoding='utf-8')
    monkeypatch.setattr(sys.modules[__name__], 'SOURCE_ROOTS', {'pydantic_ai': source_root})
    assert _guarded_http_sites() == {}


def test_guard_scan_reports_an_unreviewed_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file that aliases a guarded client through the filter is still reported as unreviewed."""
    source_root = tmp_path / 'pydantic_ai'
    (source_root / 'providers').mkdir(parents=True)
    (source_root / 'providers' / 'new_client.py').write_text(
        'from httpx2 import AsyncClient as Client\n\n\ndef build():\n    return Client()\n',
        encoding='utf-8',
    )
    (source_root / 'unrelated.py').write_text('# 中文注释\nVALUE = 1\n', encoding='utf-8')
    monkeypatch.setattr(sys.modules[__name__], 'SOURCE_ROOTS', {'pydantic_ai': source_root})
    monkeypatch.setattr(sys.modules[__name__], 'REVIEWED_HTTP_CLIENT_SITES', {})
    assert _guarded_http_sites() == {'pydantic_ai/providers/new_client.py': {'httpx2.AsyncClient'}}
    with pytest.raises(AssertionError, match=r"\['pydantic_ai/providers/new_client\.py'\]"):
        test_no_unreviewed_http_client_is_created()

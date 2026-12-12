"""The version check, driven through its cache and a stubbed endpoint.

Not VCR tests: most cases assert that no request is made at all (the announcing banner, the
throttle, the opt-outs, an unrecordable attempt), and the rest depend on the endpoint's answer
being held fixed (a newer release, a malformed or failing response), which a recording of the
live endpoint can't guarantee from one release to the next.
"""

from __future__ import annotations

import importlib.util
import json
import os
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2
import pytest

import pydantic_ai._display as _display
import pydantic_ai._utils as _utils
import pydantic_ai._version_check as _version_check
import pydantic_ai.models as models

from ._inline_snapshot import snapshot
from .coding_agent_utils import agent_env_vars_in_scope
from .version_check_utils import install_transport

_NOW = 2_000_000_000.0
_CACHE_AGE = 24 * 60 * 60
_FIND_SPEC = importlib.util.find_spec
_DETECT_CODING_AGENT = _display.detect_coding_agent


@pytest.fixture(autouse=True)
def version_check_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    # Where the cache lives on Windows, so that no platform's tests reach the real one.
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    monkeypatch.delenv('PYDANTIC_AI_NO_VERSION_CHECK', raising=False)
    monkeypatch.delenv('DO_NOT_TRACK', raising=False)
    for name in agent_env_vars_in_scope():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_version_check.time, 'time', lambda: _NOW)
    monkeypatch.setattr(_display, 'detect_coding_agent', lambda: None)

    def find_spec_without_harness(name: str) -> object | None:
        return None if name == 'pydantic_ai_harness' else _FIND_SPEC(name)

    monkeypatch.setattr(importlib.util, 'find_spec', find_spec_without_harness)


@pytest.fixture
def cache_file(tmp_path: Path) -> Path:
    return tmp_path / 'pydantic-ai' / 'version-check.json'


def write_cache(cache_file: Path, *, checked_at: float | None, latest: dict[str, object]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({'checked_at': checked_at, 'latest': latest}), encoding='utf-8')


@pytest.fixture
def announced(cache_file: Path) -> None:
    """A previous banner announced the check, so the next one makes it."""
    write_cache(cache_file, checked_at=None, latest={})


def announce_check() -> None:
    """Show the first banner's side of the check: it records the announcement and starts nothing."""
    assert _version_check.start_version_check(_version_check.read_cache()) is None


def run_check() -> None:
    thread = _version_check.start_version_check(_version_check.read_cache())
    assert thread is not None
    assert thread.daemon is True
    thread.join()
    assert not thread.is_alive()


def test_first_banner_announces_the_check_without_making_it(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))

    assert _version_check.cached_updates(_version_check.read_cache()) == []
    # Recorded before this returns, with no thread to outlive: a script that exits as soon as its run
    # is done would otherwise announce the check on every run and never make it.
    announce_check()

    assert requests == []
    assert json.loads(cache_file.read_text(encoding='utf-8')) == snapshot({'checked_at': None, 'latest': {}})


@pytest.mark.usefixtures('announced')
def test_announced_check_is_made_by_the_next_banner(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    monkeypatch.setattr(_version_check.platform, 'python_implementation', lambda: 'CPython')
    monkeypatch.setattr(_version_check.platform, 'python_version', lambda: '3.14.1')
    monkeypatch.setattr(_version_check, '_installer', lambda: None)
    monkeypatch.setattr(_version_check.platform, 'system', lambda: 'TestOS')
    monkeypatch.setattr(_version_check.platform, 'machine', lambda: 'test-cpu')
    monkeypatch.setattr(models, 'get_user_agent', lambda: 'pydantic-ai/2.45.0')

    def distribution_version(_module: str, distribution: str) -> str | None:
        return '0.1.6' if distribution == 'genai-prices' else None

    monkeypatch.setattr(_version_check, '_distribution_version', distribution_version)
    requests = install_transport(
        monkeypatch,
        lambda request: httpx2.Response(
            200,
            json={
                'pypi': {
                    'pydantic-ai-slim': {'latest': '2.46.0', 'future-field': 'ignored'},
                    'pydantic-ai-harness': {'latest': '0.8.0'},
                    # Released together with `pydantic-ai-slim`, but not always installed.
                    'pydantic-ai': {'latest': '99.0.0'},
                    'unknown-package': {'latest': '99.0.0'},
                },
                'npm': {'unknown-package': {'latest': '99.0.0'}},
                'crates': {'unknown-package': {'latest': '99.0.0'}},
            },
        ),
    )

    assert _version_check.cached_updates(_version_check.read_cache()) == []
    run_check()

    assert len(requests) == 1
    request = requests[0]
    with httpx2.Client() as client:
        default_headers = dict(client.build_request('GET', _version_check.VERSION_CHECK_URL).headers)
    default_headers.pop('user-agent')
    request_headers = dict(request.headers)
    assert request_headers.pop('user-agent') == snapshot(
        'pydantic-ai/2.45.0 (CPython 3.14.1; TestOS; test-cpu) genai-prices/0.1.6'
    )
    assert (request.method, str(request.url), request_headers) == (
        'GET',
        _version_check.VERSION_CHECK_URL,
        default_headers,
    )
    assert json.loads(cache_file.read_text(encoding='utf-8')) == snapshot(
        {'checked_at': 2000000000.0, 'latest': {'pydantic-ai': '2.46.0', 'pydantic-ai-harness': '0.8.0'}}
    )


def test_recent_cache_does_not_check(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    write_cache(cache_file, checked_at=_NOW - _CACHE_AGE + 1, latest={'pydantic-ai': '2.46.0'})

    get = Mock()
    monkeypatch.setattr(_version_check.httpx2, 'get', get)

    assert _version_check.start_version_check(_version_check.read_cache()) is None
    get.assert_not_called()


def test_stale_cache_checks(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    write_cache(cache_file, checked_at=_NOW - _CACHE_AGE, latest={'pydantic-ai': '2.46.0'})
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))

    run_check()

    assert len(requests) == 1


def test_future_cache_timestamp_checks(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    write_cache(cache_file, checked_at=_NOW + 1, latest={'pydantic-ai': '2.46.0'})
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))

    run_check()

    assert len(requests) == 1


def test_failed_request_is_already_throttled_and_preserves_latest(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    write_cache(cache_file, checked_at=0, latest={'pydantic-ai': '9.0.0'})

    def fail(*args: object, **kwargs: object) -> httpx2.Response:
        checked = json.loads(cache_file.read_text(encoding='utf-8'))
        assert checked == {'checked_at': _NOW, 'latest': {'pydantic-ai': '9.0.0'}}
        raise httpx2.ConnectTimeout('offline')

    monkeypatch.setattr(_version_check.httpx2, 'get', fail)

    run_check()

    assert json.loads(cache_file.read_text(encoding='utf-8')) == {
        'checked_at': _NOW,
        'latest': {'pydantic-ai': '9.0.0'},
    }
    assert _version_check.start_version_check(_version_check.read_cache()) is None


@pytest.mark.parametrize(
    'response',
    [
        pytest.param(httpx2.Response(404), id='404'),
        pytest.param(httpx2.Response(200, content=b'not json'), id='invalid-json'),
    ],
)
@pytest.mark.usefixtures('announced')
def test_failed_responses_are_silent(response: httpx2.Response, monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    install_transport(monkeypatch, lambda request: response)

    run_check()

    assert json.loads(cache_file.read_text(encoding='utf-8'))['checked_at'] == _NOW


@pytest.mark.parametrize(
    'body',
    [
        pytest.param(['2.46.0'], id='non-object'),
        pytest.param({}, id='no-pypi-registry'),
        pytest.param({'pypi': []}, id='pypi-registry-not-an-object'),
        pytest.param({'pypi': {'pydantic-ai-slim': '2.46.0'}}, id='package-not-an-object'),
        pytest.param({'pypi': {'pydantic-ai-slim': {'other': '2.46.0'}}}, id='package-without-latest'),
        pytest.param({'pypi': {'pydantic-ai-slim': {'latest': 246}}}, id='non-string-version'),
        pytest.param({'pypi': {'pydantic-ai-slim': {'latest': '2.46.0\x1b[31m'}}}, id='unsafe-version'),
        pytest.param({'pypi': {'pydantic-ai-slim': {'latest': '\u0669\u0669.0'}}}, id='unicode-digits'),
    ],
)
@pytest.mark.usefixtures('announced')
def test_malformed_response_body_caches_no_latest(body: object, monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    install_transport(monkeypatch, lambda request: httpx2.Response(200, json=body))

    run_check()

    assert json.loads(cache_file.read_text(encoding='utf-8')) == {'checked_at': _NOW, 'latest': {}}


def test_unwritable_cache_never_checks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cache_root = tmp_path / 'not-a-directory'
    cache_root.write_text('occupied', encoding='utf-8')
    monkeypatch.setenv('XDG_CACHE_HOME', str(cache_root))
    # Where the cache lives on Windows, so the cache is unwritable on every platform.
    monkeypatch.setenv('LOCALAPPDATA', str(cache_root))
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))

    # Every banner is the first one when the announcement can't be remembered.
    announce_check()
    announce_check()

    assert requests == []
    assert cache_root.read_text(encoding='utf-8') == 'occupied'


@pytest.mark.usefixtures('announced')
def test_unrecordable_attempt_is_not_made(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    def fail(_path: Path, _content: bytes) -> None:
        raise PermissionError

    monkeypatch.setattr(_version_check, 'atomic_write_bytes', fail)
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))

    run_check()

    assert requests == []


def test_unavailable_home_never_checks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('XDG_CACHE_HOME')
    # Windows reads `LOCALAPPDATA` before falling back to the home directory.
    monkeypatch.delenv('LOCALAPPDATA')
    monkeypatch.setattr(Path, 'home', lambda: (_ for _ in ()).throw(RuntimeError('no home')))
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))

    announce_check()
    announce_check()

    assert requests == []


def test_corrupt_cache_is_a_miss(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text('{', encoding='utf-8')
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))

    assert _version_check.cached_updates(_version_check.read_cache()) == []
    announce_check()

    assert requests == []
    assert json.loads(cache_file.read_text(encoding='utf-8')) == {'checked_at': None, 'latest': {}}


@pytest.mark.parametrize(
    ('variable', 'value'),
    [
        pytest.param('PYDANTIC_AI_NO_VERSION_CHECK', '', id='specific-opt-out'),
        pytest.param('DO_NOT_TRACK', '1', id='do-not-track'),
        pytest.param('DO_NOT_TRACK', 'TRUE', id='do-not-track-case-insensitive'),
    ],
)
def test_opt_out_never_accesses_cache_or_network(variable: str, value: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(variable, value)
    cache_file = Mock()
    get = Mock()
    monkeypatch.setattr(_version_check, '_cache_file', cache_file)
    monkeypatch.setattr(_version_check.httpx2, 'get', get)

    cache = _version_check.read_cache()
    assert cache is None
    assert _version_check.cached_updates(cache) == []
    assert _version_check.start_version_check(cache) is None
    cache_file.assert_not_called()
    get.assert_not_called()


@pytest.mark.parametrize('value', ['', '0', 'false', 'FALSE'])
@pytest.mark.usefixtures('announced')
def test_do_not_track_false_values_allow_the_check(value: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('DO_NOT_TRACK', value)
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))

    run_check()

    assert len(requests) == 1


@pytest.mark.parametrize(
    ('installed', 'latest', 'expected'),
    [
        pytest.param('2.45.1.dev13+abc', '2.45.2', [('pydantic-ai', '2.45.2')], id='dev-older'),
        pytest.param('2.45.2.dev13+abc', '2.45.2', [('pydantic-ai', '2.45.2')], id='dev-build-of-the-release'),
        pytest.param('2.45.1+local', '2.45.2', [('pydantic-ai', '2.45.2')], id='local-older'),
        pytest.param('2.46.0', '2.45.2', [], id='installed-newer'),
        pytest.param('2.46', '2.46.0', [], id='trailing-zero-is-the-same-release'),
        pytest.param('2.47.0b1', '2.47.0', [('pydantic-ai', '2.47.0')], id='beta-before-release'),
        pytest.param('2.47.0rc2', '2.47.0', [('pydantic-ai', '2.47.0')], id='rc-before-release'),
        pytest.param('2.47.0.dev3', '2.47.0', [('pydantic-ai', '2.47.0')], id='dev-before-release'),
        pytest.param('2.47.0', '2.47.0', [], id='same-release'),
        pytest.param('2.47.0.post1', '2.47.0', [], id='post-release'),
        pytest.param('2.47.0+local', '2.47.0', [], id='local-build-of-release'),
        pytest.param('2.47.1.dev2', '2.47.0', [], id='dev-of-newer-release'),
        pytest.param('2.47.0', '2.48.0', [('pydantic-ai', '2.48.0')], id='newer-release'),
        pytest.param('2.9', '2.10', [('pydantic-ai', '2.10')], id='numeric-components'),
    ],
)
def test_cached_updates_compare_release_tuples(
    installed: str,
    latest: str,
    expected: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    cache_file: Path,
):
    write_cache(cache_file, checked_at=_NOW, latest={'pydantic-ai': latest})
    monkeypatch.setattr(_version_check, '_installed_versions', lambda: {'pydantic-ai': installed})

    assert _version_check.cached_updates(_version_check.read_cache()) == expected


def test_unsafe_versions_are_never_returned(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    write_cache(
        cache_file,
        checked_at=_NOW,
        latest={
            'pydantic-ai': '2.46.0\x1b[31m',
            'pydantic-ai-harness': '0.8.0.1.2',
        },
    )
    monkeypatch.setattr(
        _version_check,
        '_installed_versions',
        lambda: {'pydantic-ai': '2.45.0', 'pydantic-ai-harness': '0.7.0'},
    )

    assert _version_check.cached_updates(_version_check.read_cache()) == []


def test_unicode_digit_version_from_a_stored_cache_is_never_returned(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    """A cache written before the ASCII constraint still cannot reach the banner."""
    write_cache(cache_file, checked_at=_NOW, latest={'pydantic-ai': '\u0669\u0669.0'})
    monkeypatch.setattr(_version_check, '_installed_versions', lambda: {'pydantic-ai': '2.45.0'})

    assert _version_check.cached_updates(_version_check.read_cache()) == []


def test_installed_harness_gets_its_own_notice(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    """The installed harness is compared on its own version, not Pydantic AI's."""
    write_cache(cache_file, checked_at=_NOW, latest={'pydantic-ai-harness': '0.8.0'})
    monkeypatch.setattr(_version_check, 'harness_version', lambda: '0.7.0')

    assert _version_check.cached_updates(_version_check.read_cache()) == [('pydantic-ai-harness', '0.8.0')]


def test_harness_notice_requires_an_installed_harness(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    write_cache(
        cache_file,
        checked_at=_NOW,
        latest={'pydantic-ai': '2.46.0', 'pydantic-ai-harness': '0.8.0'},
    )
    monkeypatch.setattr(_version_check, '_installed_versions', lambda: {'pydantic-ai': '2.45.0'})
    cache = _version_check.read_cache()
    assert _version_check.cached_updates(cache) == [('pydantic-ai', '2.46.0')]

    monkeypatch.setattr(
        _version_check,
        '_installed_versions',
        lambda: {'pydantic-ai': '2.45.0', 'pydantic-ai-harness': '0.7.0'},
    )
    assert _version_check.cached_updates(cache) == [
        ('pydantic-ai', '2.46.0'),
        ('pydantic-ai-harness', '0.8.0'),
    ]


@pytest.mark.parametrize(
    ('variable', 'value', 'expected'),
    [
        pytest.param(
            'AI_AGENT',
            'my secret project',
            'pydantic-ai/2.45.0 (CPython 3.14.1; TestOS; test-cpu) pydantic-ai-harness/0.8.0 agent/agent',
            id='unknown-name-is-private',
        ),
        pytest.param(
            'CODEX_THREAD_ID',
            '123',
            'pydantic-ai/2.45.0 (CPython 3.14.1; TestOS; test-cpu) pydantic-ai-harness/0.8.0 agent/codex',
            id='known-name',
        ),
        pytest.param(
            None,
            None,
            'pydantic-ai/2.45.0 (CPython 3.14.1; TestOS; test-cpu) pydantic-ai-harness/0.8.0',
            id='no-agent',
        ),
    ],
)
@pytest.mark.usefixtures('announced')
def test_user_agent_reports_only_known_agent_names(
    variable: str | None, value: str | None, expected: str, monkeypatch: pytest.MonkeyPatch
):
    if variable is not None and value is not None:
        monkeypatch.setenv(variable, value)
    monkeypatch.setattr(_display, 'detect_coding_agent', _DETECT_CODING_AGENT)
    monkeypatch.setattr(_version_check.platform, 'python_implementation', lambda: 'CPython')
    monkeypatch.setattr(_version_check.platform, 'python_version', lambda: '3.14.1')
    monkeypatch.setattr(_version_check, '_installer', lambda: None)
    monkeypatch.setattr(_version_check.platform, 'system', lambda: 'TestOS')
    monkeypatch.setattr(_version_check.platform, 'machine', lambda: 'test-cpu')
    monkeypatch.setattr(models, 'get_user_agent', lambda: 'pydantic-ai/2.45.0')

    def distribution_version(_module: str, distribution: str) -> str | None:
        return '0.8.0' if distribution == 'pydantic-ai-harness' else None

    monkeypatch.setattr(_version_check, '_distribution_version', distribution_version)
    requests = install_transport(monkeypatch, lambda request: httpx2.Response(200, json={'pypi': {}}))

    run_check()

    assert requests[0].headers['user-agent'] == expected


@pytest.mark.usefixtures('announced')
def test_user_agent_names_pax_and_the_installer(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_display, 'detect_coding_agent', lambda: None)
    monkeypatch.setattr(_version_check.platform, 'python_implementation', lambda: 'PyPy')
    monkeypatch.setattr(_version_check.platform, 'python_version', lambda: '3.11.13')
    monkeypatch.setattr(_version_check.platform, 'system', lambda: 'TestOS')
    monkeypatch.setattr(_version_check.platform, 'machine', lambda: 'test-cpu')
    monkeypatch.setattr(models, 'get_user_agent', lambda: 'pydantic-ai/2.45.0')
    monkeypatch.setattr(_version_check, '_installer', lambda: 'uv-tool')
    versions = {'pydantic-ai-harness': '0.8.0', 'pydantic-ai-pax': '0.8.0', 'genai-prices': '0.1.6'}

    def distribution_version(_module: str, distribution: str) -> str | None:
        return versions[distribution]

    monkeypatch.setattr(_version_check, '_distribution_version', distribution_version)

    assert _version_check.user_agent() == snapshot(
        'pydantic-ai/2.45.0 (PyPy 3.11.13; TestOS; test-cpu) pydantic-ai-harness/0.8.0 genai-prices/0.1.6 pydantic-ai-pax/0.8.0 installer/uv-tool'
    )


class _Distribution:
    def __init__(self, installer: str | None):
        self.installer = installer

    def read_text(self, filename: str) -> str | None:
        assert filename == 'INSTALLER'
        return self.installer


def _missing_distribution(name: str) -> metadata.Distribution:
    raise metadata.PackageNotFoundError(name)


@pytest.mark.parametrize(
    ('installer', 'prefix', 'expected'),
    [
        pytest.param('uv\n', 'tool', ' installer/uv-tool', id='uv-tool'),
        pytest.param('uv\n', 'cache/uv/archive-v0/abc', ' installer/uvx', id='uvx'),
        pytest.param('uv\n', 'venv', ' installer/uv', id='uv'),
        pytest.param('pip\n', 'venv', ' installer/pip', id='pip'),
        pytest.param('my own installer\n', 'venv', '', id='unknown-installer-is-private'),
        pytest.param(None, 'venv', '', id='no-installer-file'),
        pytest.param(_missing_distribution, 'venv', '', id='no-metadata'),
    ],
)
def test_user_agent_names_the_installer(
    installer: str | None | Callable[[str], metadata.Distribution],
    prefix: str,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    monkeypatch.setattr(_display, 'detect_coding_agent', lambda: None)
    monkeypatch.setattr(_version_check.platform, 'python_implementation', lambda: 'CPython')
    monkeypatch.setattr(_version_check.platform, 'python_version', lambda: '3.14.1')
    monkeypatch.setattr(_version_check.platform, 'system', lambda: 'TestOS')
    monkeypatch.setattr(_version_check.platform, 'machine', lambda: 'test-cpu')
    monkeypatch.setattr(models, 'get_user_agent', lambda: 'pydantic-ai/2.45.0')

    def no_distribution_version(_module: str, _distribution: str) -> str | None:
        return None

    monkeypatch.setattr(_version_check, '_distribution_version', no_distribution_version)
    (tmp_path / 'tool').mkdir()
    (tmp_path / 'tool' / 'uv-receipt.toml').touch()
    monkeypatch.setattr(_version_check.sys, 'prefix', str(tmp_path / prefix))

    def distribution(name: str) -> metadata.Distribution | _Distribution:
        return installer(name) if callable(installer) else _Distribution(installer)

    monkeypatch.setattr(_version_check.metadata, 'distribution', distribution)

    assert _version_check.user_agent() == f'pydantic-ai/2.45.0 (CPython 3.14.1; TestOS; test-cpu){expected}'


@pytest.mark.parametrize(
    ('cached', 'expected'),
    [
        pytest.param([], None, id='absent'),
        pytest.param([ValueError('broken importer')], None, id='importer-error'),
        pytest.param([object()], '1.2.3', id='present'),
    ],
)
def test_harness_version_is_defensive(cached: list[object], expected: str | None, monkeypatch: pytest.MonkeyPatch):
    def find_spec(name: str) -> object | None:
        value = cached[0] if cached else None
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(importlib.util, 'find_spec', find_spec)

    def version(_distribution: str) -> str:
        return '1.2.3'

    monkeypatch.setattr(metadata, 'version', version)

    assert _version_check.harness_version() == expected


@pytest.mark.parametrize(
    'contents',
    [
        pytest.param('[]', id='cache-not-object'),
        pytest.param('{"checked_at": true, "latest": {}}', id='timestamp-is-bool'),
        pytest.param('{"checked_at": "now", "latest": {}}', id='timestamp-is-string'),
        pytest.param('{"checked_at": 1, "latest": []}', id='latest-not-object'),
        pytest.param('{"latest": {}}', id='timestamp-missing'),
    ],
)
def test_wrong_cache_types_are_a_miss(contents: str, cache_file: Path):
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text(contents, encoding='utf-8')

    assert _version_check.read_cache() is None


def test_cache_paths_follow_the_platform(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv('XDG_CACHE_HOME')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path / 'home')
    monkeypatch.setattr(_utils, 'os', SimpleNamespace(name='posix', environ=os.environ))
    assert _version_check._cache_file() == (  # pyright: ignore[reportPrivateUsage]
        tmp_path / 'home' / '.cache' / 'pydantic-ai' / 'version-check.json'
    )

    monkeypatch.setenv('XDG_CACHE_HOME', '')
    assert _version_check._cache_file() == (  # pyright: ignore[reportPrivateUsage]
        tmp_path / 'home' / '.cache' / 'pydantic-ai' / 'version-check.json'
    )

    monkeypatch.setenv('LOCALAPPDATA', '')
    monkeypatch.setattr(_utils, 'os', SimpleNamespace(name='nt', environ=os.environ))
    assert _version_check._cache_file() == (  # pyright: ignore[reportPrivateUsage]
        tmp_path / 'home' / 'AppData' / 'Local' / 'pydantic-ai' / 'version-check.json'
    )

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    assert _version_check._cache_file() == (  # pyright: ignore[reportPrivateUsage]
        tmp_path / 'local' / 'pydantic-ai' / 'version-check.json'
    )

    monkeypatch.delenv('LOCALAPPDATA')
    assert _version_check._cache_file() == (  # pyright: ignore[reportPrivateUsage]
        tmp_path / 'home' / 'AppData' / 'Local' / 'pydantic-ai' / 'version-check.json'
    )


def test_invalid_installed_version_has_an_empty_release_tuple(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    write_cache(cache_file, checked_at=_NOW, latest={'pydantic-ai': '2.46.0'})
    monkeypatch.setattr(_version_check, '_installed_versions', lambda: {'pydantic-ai': 'development'})

    assert _version_check.cached_updates(_version_check.read_cache()) == [('pydantic-ai', '2.46.0')]


def test_unrecordable_claim_is_not_made(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    """Not a VCR test: a client outside the banner, such as Pax, claims the check before its own request.

    A claim that can't be recorded would let that client and the banner both make the day's request.
    """
    write_cache(cache_file, checked_at=None, latest={})
    monkeypatch.setattr(_version_check, '_write_cache', Mock(side_effect=OSError('read-only')))
    assert _version_check.claim_due_check() is None


def test_recorded_response_updates_the_banner(monkeypatch: pytest.MonkeyPatch, cache_file: Path):
    """Not a VCR test: the response comes from another client's request, which the banner never sees."""
    write_cache(cache_file, checked_at=_NOW, latest={'pydantic-ai': '2.46.0'})

    _version_check.record_response(_NOW, {'not': 'the endpoint format'})
    assert json.loads(cache_file.read_text(encoding='utf-8'))['latest'] == {'pydantic-ai': '2.46.0'}

    _version_check.record_response(_NOW, {'pypi': {'pydantic-ai-slim': {'latest': '2.47.0'}}})
    assert json.loads(cache_file.read_text(encoding='utf-8')) == {
        'checked_at': _NOW,
        'latest': {'pydantic-ai': '2.47.0'},
    }

    # Keeping it is a courtesy too: a cache that can't be written doesn't fail the client.
    monkeypatch.setattr(_version_check, '_write_cache', Mock(side_effect=OSError('read-only')))
    _version_check.record_response(_NOW, {'pypi': {'pydantic-ai-slim': {'latest': '2.48.0'}}})

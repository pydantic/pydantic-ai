"""Best-effort checks for newer Pydantic AI releases."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import sys
import threading
import time
from contextlib import suppress
from importlib import metadata
from pathlib import Path

import httpx2
from typing_extensions import TypedDict

from ._utils import atomic_write_bytes, is_str_dict, user_cache_dir

VERSION_CHECK_URL = 'https://info.pydantic.dev/versions.json'
"""Reports the latest release of every package Pydantic publishes, keyed by registry and then by name.

Read as `{'pypi': {'pydantic-ai-slim': {'latest': '2.46.0'}}}`. The endpoint only ever adds keys, so
anything this doesn't recognise is ignored rather than treated as a malformed response.
"""

_CHECK_INTERVAL = 24 * 60 * 60
ANNOUNCEMENT = 'checks for updates daily from the next run — or PYDANTIC_AI_NO_VERSION_CHECK=1'
"""The line the first banner shows instead of making the check: the library's banner and Pax's launch banner."""
_VERSION_PATTERN = re.compile(r'^\d+(?:\.\d+){0,3}$', re.ASCII)
_RELEASE_PATTERN = re.compile(r'^\d+(?:\.\d+)*')
_PRE_RELEASE_PATTERN = re.compile(r'^\d+(?:\.\d+)*[.-]?(?:a|b|c|rc|alpha|beta|pre|preview|dev)', re.IGNORECASE)
_DISTRIBUTIONS = {'pydantic-ai-slim': 'pydantic-ai', 'pydantic-ai-harness': 'pydantic-ai-harness'}
"""The endpoint's package for each name the banner shows a version under.

`pydantic-ai-slim` is the one distribution every install has, whether it came in through `pydantic-ai`,
`pydantic-ai-slim` or `clai`, and all of them are released together under one version.
"""


class VersionCache(TypedDict):
    checked_at: float | None
    """When the last check was made, or `None` when the banner has announced the check but not yet made one."""
    latest: dict[str, str]


def version_check_enabled() -> bool:
    """Whether the environment allows the version check."""
    if 'PYDANTIC_AI_NO_VERSION_CHECK' in os.environ:
        return False
    do_not_track = os.environ.get('DO_NOT_TRACK', '')
    return do_not_track.lower() in ('', '0', 'false')


def announcing(cache: VersionCache | None) -> bool:
    """Whether the banner showing `cache` is the one that announces the check, before any is made."""
    return cache is None and version_check_enabled()


def cached_updates(cache: VersionCache | None) -> list[tuple[str, str]]:
    """Return newer releases found in the cache, without making a request."""
    if not version_check_enabled() or cache is None:
        return []

    installed = _installed_versions()
    return [
        (distribution, latest)
        for distribution in _DISTRIBUTIONS.values()
        if (latest := cache['latest'].get(distribution)) is not None
        and (installed_version := installed.get(distribution)) is not None
        and _is_newer(latest, installed_version)
    ]


def start_version_check(cache: VersionCache | None) -> threading.Thread | None:
    """Start a due version check in a daemon thread, returning it for deterministic tests.

    With no `cache`, the banner calling this has just announced the check: that is recorded, and nothing is started.
    """
    if not version_check_enabled():
        return None

    if cache is None:
        # The first banner announces the check instead of making it, so that someone who would
        # rather it never ran can turn it off before the next banner does. The announcement is
        # recorded here rather than in a thread: a script whose run finishes at once exits before a
        # daemon thread gets to write it, and would announce the check on every run without ever
        # making it. Without a cache file to remember the announcement in, the check is never made.
        _record_announcement()
        return None

    now = time.time()
    if not _is_due(cache, now):
        return None

    thread = threading.Thread(target=_check_for_updates, args=(now, cache), daemon=True)
    thread.start()
    return thread


_announced_here = threading.Event()
"""Whether this process showed the announcement, so that it never makes the check it announced for the next run."""


def announce() -> bool:
    """Record the announcement for a client that shows its own banner, such as Pax, and return whether to show `ANNOUNCEMENT`.

    `True` only while no banner has announced the check and it isn't turned off. The check is then made from the
    next run on, never by this process.
    """
    if _announced_here.is_set() or not announcing(read_cache()):
        # Once per process: an unwritable cache would otherwise announce again on every banner, e.g. Pax's `/clear`.
        return False
    _announced_here.set()
    _record_announcement()
    return True


def _record_announcement() -> None:
    """Remember that a banner announced the check, so the next one makes it; a cache that can't be written never does."""
    # `RuntimeError` is a home directory `Path.home()` can't determine.
    with suppress(OSError, RuntimeError):
        _write_cache({'checked_at': None, 'latest': {}})


def claim_due_check() -> float | None:
    """Claim the version check for a client that makes the request itself, such as Pax, and return when it was claimed.

    Returns `None`, and the client must not make the request, unless a banner has announced the check and
    none was made in the last 24 hours. The claim is recorded in the shared cache before the request, so
    the banner and every such client make one request per 24 hours between them. Pass the response to
    `record_response` so the banner can show what it found.
    """
    if _announced_here.is_set() or (cache := read_cache()) is None or not _is_due(cache, now := time.time()):
        return None
    try:
        _write_cache({'checked_at': now, 'latest': cache['latest']})
    except OSError:
        return None
    return now


def record_response(checked_at: float, response: object) -> None:
    """Keep the latest versions from an endpoint response in the shared cache, as of the claim at `checked_at`."""
    if (fetched := _latest_from_response(response)) is not None:
        with suppress(OSError):
            _write_cache({'checked_at': checked_at, 'latest': fetched})


def _is_due(cache: VersionCache, now: float) -> bool:
    # A timestamp from the future is a clock that was wrong when it was written, not a check that
    # is still fresh: trusting it would put off the next check until the clock caught up with it.
    return (checked_at := cache['checked_at']) is None or not 0 <= now - checked_at < _CHECK_INTERVAL


def _check_for_updates(now: float, cache: VersionCache) -> None:
    try:
        # Record the attempt first so an unavailable endpoint or an interrupted process does not
        # turn every subsequent banner into another request. When it can't be recorded, this raises
        # and the request isn't made, for the same reason.
        _write_cache({'checked_at': now, 'latest': cache['latest']})

        response = httpx2.get(
            VERSION_CHECK_URL,
            headers={'User-Agent': user_agent()},
            timeout=httpx2.Timeout(timeout=5, connect=2),
        )
        response.raise_for_status()
        if (fetched := _latest_from_response(response.json())) is not None:
            _write_cache({'checked_at': now, 'latest': fetched})
    except Exception:
        # The version check is a courtesy, and a courtesy that fails is not worth an agent run.
        pass


def _cache_file() -> Path:
    return user_cache_dir() / 'version-check.json'


def read_cache() -> VersionCache | None:
    """Read and validate the version cache when the version check is enabled."""
    if not version_check_enabled():
        return None

    try:
        data = json.loads(_cache_file().read_bytes())
        if not is_str_dict(data):
            return None
        if 'checked_at' not in data:
            return None
        checked_at = data['checked_at']
        if checked_at is not None and (not isinstance(checked_at, (int, float)) or isinstance(checked_at, bool)):
            return None
        latest = _validated_latest(data.get('latest'))
        if latest is None:
            return None
        return {'checked_at': None if checked_at is None else float(checked_at), 'latest': latest}
    except Exception:
        return None


def _write_cache(cache: VersionCache) -> None:
    atomic_write_bytes(_cache_file(), json.dumps(cache, separators=(',', ':')).encode())


def _validated_latest(value: object) -> dict[str, str] | None:
    if not is_str_dict(value):
        return None

    latest: dict[str, str] = {}
    for distribution in _DISTRIBUTIONS.values():
        version = value.get(distribution)
        if isinstance(version, str) and _VERSION_PATTERN.fullmatch(version):
            latest[distribution] = version
    return latest


def _latest_from_response(value: object) -> dict[str, str] | None:
    """Flatten the endpoint's `registry -> package -> {'latest': version}` into what the cache keeps."""
    if not is_str_dict(value) or not is_str_dict(packages := value.get('pypi')):
        return None
    return _validated_latest(
        {
            shown_as: package.get('latest')
            for name, shown_as in _DISTRIBUTIONS.items()
            if is_str_dict(package := packages.get(name))
        }
    )


def _installed_versions() -> dict[str, str]:
    from . import __version__

    installed = {'pydantic-ai': __version__}
    if (harness := harness_version()) is not None:
        installed['pydantic-ai-harness'] = harness
    return installed


def harness_version() -> str | None:
    """The installed Pydantic AI Harness version, or `None` when it isn't installed or can't be read.

    The one lookup the banner, the update notice and the `User-Agent` share, so that the three can't
    disagree about which harness is installed.
    """
    return _distribution_version('pydantic_ai_harness', 'pydantic-ai-harness')


def _distribution_version(module: str, distribution: str) -> str | None:
    try:
        if importlib.util.find_spec(module) is not None:
            return metadata.version(distribution)
    except Exception:
        # Best-effort enrichment: a package is named only when it can be found and named without
        # trouble. `find_spec` raises for a module whose `__spec__` is None and for anything a
        # custom importer objects to, and the distribution can be missing or unreadable.
        pass
    return None


def user_agent(*, pax: bool = False) -> str:
    """The version check's pip-style `User-Agent`, which Pax also sends when it makes the check itself."""
    # Imported at call time so this module remains safe to reach from the banner during package
    # initialization, like the banner's own version lookup.
    from . import _display, models

    python = f'{platform.python_implementation()} {platform.python_version()}'
    header = f'{models.get_user_agent()} ({python}; {platform.system()}; {platform.machine()})'
    products = {
        'pydantic-ai-harness': harness_version(),
        'genai-prices': _distribution_version('genai_prices', 'genai-prices'),
        'pydantic-ai-pax': _distribution_version('pydantic_ai_pax', 'pydantic-ai-pax'),
    }
    for distribution, version in products.items():
        if version is not None:
            header += f' {distribution}/{version}'
    if (installer := _installer()) is not None:
        header += f' installer/{installer}'
    if pax:
        header += ' agent/pax'
    elif agent := _display.known_coding_agent():
        header += f' agent/{agent}'
    return header


_KNOWN_INSTALLERS = frozenset({'pip', 'uv'})
"""Installers the `User-Agent` names. Anything else in a package's `INSTALLER` file is left out rather than sent."""


def _installer() -> str | None:
    """How Pydantic AI was installed: `uv-tool`, `uvx`, or the installer its metadata names, as far as that's known.

    Read from what the install leaves behind rather than from how this process was started: the
    `INSTALLER` file a package's metadata carries, the receipt `uv tool install` writes into its
    environment, and the cache directory `uvx` runs its throwaway environments from.
    """
    try:
        installer = (metadata.distribution('pydantic-ai-slim').read_text('INSTALLER') or '').strip().lower()
        if installer == 'uv':
            prefix = Path(sys.prefix)
            if (prefix / 'uv-receipt.toml').is_file():
                return 'uv-tool'
            if 'archive-v0' in prefix.parts:
                return 'uvx'
        return installer if installer in _KNOWN_INSTALLERS else None
    except (metadata.PackageNotFoundError, OSError, ValueError):
        # Best-effort enrichment, like the package versions: left out when it can't be read. A metadata
        # file that isn't valid UTF-8 raises `UnicodeDecodeError`, a `ValueError`.
        return None


def _is_newer(latest: str, installed: str) -> bool:
    """Whether the plain release `latest` comes after `installed`, which may carry any suffix."""
    if (latest_release := _release_tuple(latest)) != (installed_release := _release_tuple(installed)):
        return latest_release > installed_release
    # A pre-release or development build comes before the release it leads up to, so someone on
    # `2.47.0b1` hears when `2.47.0` is out. A post-release or local build of it does not.
    return _PRE_RELEASE_PATTERN.match(installed) is not None


def _release_tuple(version: str) -> tuple[int, ...]:
    match = _RELEASE_PATTERN.match(version)
    if match is None:
        return ()
    release = list(map(int, match.group().split('.')))
    # Trailing zeros are dropped so that `2.46` and `2.46.0` compare as the same release.
    while release and release[-1] == 0:
        release.pop()
    return tuple(release)

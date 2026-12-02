"""Download Chrome for Testing or CloakBrowser binaries for the current OS and architecture."""

from __future__ import annotations

import hashlib
import os
import platform
import stat
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import anyio
import httpx

CFT_LAST_KNOWN_GOOD_URL = (
    'https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json'
)

CLOAK_RELEASES_BASE = 'https://github.com/CloakHQ/cloakbrowser/releases/download'
# Pinned free CloakBrowser releases (no key or sign-in required).
_CLOAK_BUILDS: dict[str, tuple[str, str, str]] = {
    'darwin-arm64': (
        '145.0.7632.109.2',
        'cloakbrowser-darwin-arm64.tar.gz',
        'Chromium.app/Contents/MacOS/Chromium',
    ),
    'darwin-x64': (
        '145.0.7632.109.2',
        'cloakbrowser-darwin-x64.tar.gz',
        'Chromium.app/Contents/MacOS/Chromium',
    ),
    'linux-x64': (
        '146.0.7680.177.5',
        'cloakbrowser-linux-x64.tar.gz',
        'chrome',
    ),
    'linux-arm64': (
        '146.0.7680.177.4',
        'cloakbrowser-linux-arm64.tar.gz',
        'chrome',
    ),
    'windows-x64': (
        '146.0.7680.177.5',
        'cloakbrowser-windows-x64.zip',
        'chrome.exe',
    ),
}


def chrome_for_testing_platform() -> str:
    """Return the Chrome-for-Testing platform key for this machine."""
    machine = platform.machine().lower()
    if sys.platform == 'darwin':
        return 'mac-arm64' if machine in ('arm64', 'aarch64') else 'mac-x64'
    if sys.platform == 'win32':
        return 'win64' if machine in ('amd64', 'x86_64', 'arm64') else 'win32'
    if sys.platform.startswith('linux') and machine in ('x86_64', 'amd64'):
        return 'linux64'
    raise RuntimeError(f'No official Chrome for Testing build for {sys.platform}/{machine}.')


def _binary_relative_path(plat: str) -> Path:
    if plat in ('mac-arm64', 'mac-x64'):
        return (
            Path(f'chrome-{plat}')
            / 'Google Chrome for Testing.app'
            / 'Contents'
            / 'MacOS'
            / 'Google Chrome for Testing'
        )
    if plat in ('win64', 'win32'):
        return Path(f'chrome-{plat}') / 'chrome.exe'
    return Path(f'chrome-{plat}') / 'chrome'


def _extract_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path, dest_resolved: Path) -> None:
    target = (dest / info.filename).resolve()
    if not target.is_relative_to(dest_resolved):
        raise RuntimeError(f'Refusing to extract path outside destination: {info.filename}')
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        link_target = zf.read(info).decode('utf-8')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(link_target, target)
        return
    if info.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(info) as src, target.open('wb') as dst:
        while chunk := src.read(65536):
            dst.write(chunk)
    if mode:
        target.chmod(mode & 0o777)


def _extract_zip(archive: Path, dest: Path) -> None:
    """Extract a Chrome-for-Testing zip while preserving symlinks and POSIX executable bits."""
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            _extract_entry(zf, info, dest, dest_resolved)


async def download_chrome_for_testing(
    dest_root: Path,
    *,
    client: httpx.AsyncClient | None = None,
    manifest_url: str = CFT_LAST_KNOWN_GOOD_URL,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    """Download the latest stable Chrome for Testing into `dest_root` and return the executable path."""
    plat = chrome_for_testing_platform()
    own_client = client is None
    http = client or httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(30.0, read=300.0))
    try:
        if on_status is not None:
            on_status(f'Checking latest Chrome for Testing ({plat})...')
        resp = await http.get(manifest_url)
        resp.raise_for_status()
        data: Any = resp.json()
        stable = data['channels']['Stable']
        version = str(stable['version'])
        downloads: list[dict[str, Any]] = stable['downloads']['chrome']
        url = next((str(entry['url']) for entry in downloads if entry.get('platform') == plat), None)
        if url is None:
            raise RuntimeError(f'Chrome for Testing manifest has no download for platform {plat!r}.')

        install_dir = dest_root / version
        binary = install_dir / _binary_relative_path(plat)
        if await anyio.Path(binary).is_file():
            return binary

        await anyio.Path(install_dir).mkdir(parents=True, exist_ok=True)
        archive = install_dir / f'chrome-{plat}.zip'
        try:
            if on_status is not None:
                on_status(f'Downloading Chrome for Testing {version} ({plat})...')
            async with http.stream('GET', url) as dl:
                dl.raise_for_status()
                async with await anyio.open_file(archive, 'wb') as out:
                    async for chunk in dl.aiter_bytes(65536):
                        await out.write(chunk)
            if on_status is not None:
                on_status(f'Extracting Chrome for Testing {version}...')
            await anyio.to_thread.run_sync(partial(_extract_zip, archive, install_dir))
        finally:
            await anyio.Path(archive).unlink(missing_ok=True)
        if not await anyio.Path(binary).is_file():
            raise RuntimeError(f'Downloaded archive did not contain expected binary at {binary}')
        return binary
    finally:
        if own_client:
            await http.aclose()


def cloakbrowser_platform() -> str:
    """Return the CloakBrowser platform key for this machine."""
    machine = platform.machine().lower()
    if sys.platform == 'darwin':
        return 'darwin-arm64' if machine in ('arm64', 'aarch64') else 'darwin-x64'
    if sys.platform == 'win32' and machine in ('amd64', 'x86_64', 'arm64'):
        return 'windows-x64'
    if sys.platform.startswith('linux'):
        if machine in ('x86_64', 'amd64'):
            return 'linux-x64'
        if machine in ('aarch64', 'arm64'):
            return 'linux-arm64'
    raise RuntimeError(f'No free CloakBrowser build for {sys.platform}/{machine}.')


def cloakbrowser_extra_args(*, seed: int | None = None, headless: bool = True) -> tuple[str, ...]:
    """Build CloakBrowser fingerprint launch flags for this machine."""
    fp_seed = seed if seed is not None else _default_cloak_seed()
    fp_platform = 'macos' if sys.platform == 'darwin' else ('windows' if sys.platform == 'win32' else 'linux')
    args = (
        f'--fingerprint={fp_seed}',
        f'--fingerprint-platform={fp_platform}',
        '--lang=en-US',
        '--accept-lang=en-US,en',
    )
    return args if headless else (*args, '--ignore-gpu-blocklist')


def _default_cloak_seed() -> int:
    digest = hashlib.sha256(b'pydantic-ai-pax').digest()
    return 10000 + int.from_bytes(digest[:8], 'big') % 90000


def _extract_tar_gz(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive, 'r:gz') as tf:
        for member in tf.getmembers():
            target = (dest / member.name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise RuntimeError(f'Refusing to extract path outside destination: {member.name}')
        tf.extractall(dest, filter='fully_trusted')


def _clear_macos_quarantine(path: Path) -> None:
    if sys.platform == 'darwin':
        subprocess.run(['xattr', '-cr', str(path)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def download_cloakbrowser(
    dest_root: Path,
    *,
    client: httpx.AsyncClient | None = None,
    releases_base: str = CLOAK_RELEASES_BASE,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    """Download the pinned free CloakBrowser build into `dest_root` and return the executable path."""
    plat = cloakbrowser_platform()
    version, archive_name, rel_binary = _CLOAK_BUILDS[plat]
    install_dir = dest_root / version
    binary = install_dir / rel_binary
    if await anyio.Path(binary).is_file():
        return binary

    own_client = client is None
    http = client or httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(30.0, read=300.0))
    try:
        url = f'{releases_base}/chromium-v{version}/{archive_name}'
        await anyio.Path(install_dir).mkdir(parents=True, exist_ok=True)
        archive = install_dir / archive_name
        try:
            if on_status is not None:
                on_status(f'Downloading CloakBrowser {version} ({plat})...')
            async with http.stream('GET', url) as dl:
                dl.raise_for_status()
                async with await anyio.open_file(archive, 'wb') as out:
                    async for chunk in dl.aiter_bytes(65536):
                        await out.write(chunk)
            if on_status is not None:
                on_status(f'Extracting CloakBrowser {version}...')
            if archive_name.endswith('.zip'):
                await anyio.to_thread.run_sync(partial(_extract_zip, archive, install_dir))
            else:
                await anyio.to_thread.run_sync(partial(_extract_tar_gz, archive, install_dir))
            await anyio.to_thread.run_sync(partial(_clear_macos_quarantine, install_dir))
        finally:
            await anyio.Path(archive).unlink(missing_ok=True)
        if not await anyio.Path(binary).is_file():
            raise RuntimeError(f'Downloaded archive did not contain expected binary at {binary}')
        return binary
    finally:
        if own_client:
            await http.aclose()

"""Download Google's official Chrome for Testing binary for the current OS and architecture."""

from __future__ import annotations

import os
import platform
import stat
import sys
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

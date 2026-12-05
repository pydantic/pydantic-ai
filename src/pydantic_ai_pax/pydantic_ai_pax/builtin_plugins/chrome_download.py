"""Download Chrome for Testing, Google's Chrome build for automation, for the `cdp_browser` plugin."""

from __future__ import annotations

import os
import platform
import stat
import sys
import zipfile
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import anyio
import httpx
from pydantic import BaseModel

CFT_MANIFEST_URL = 'https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json'
"""Google's list of the current Chrome for Testing version on each channel, with a download per platform."""


class _Download(BaseModel):
    platform: str
    url: str


class _Downloads(BaseModel):
    chrome: list[_Download]


class _Channel(BaseModel):
    version: str
    downloads: _Downloads


class _Manifest(BaseModel):
    channels: dict[str, _Channel]


def chrome_for_testing_platform() -> str:
    """This machine's Chrome for Testing platform; `RuntimeError` where Google publishes no build."""
    machine = platform.machine().lower()
    if sys.platform == 'darwin':
        return 'mac-arm64' if machine in ('arm64', 'aarch64') else 'mac-x64'
    if sys.platform == 'win32':
        return 'win64' if machine in ('amd64', 'x86_64', 'arm64') else 'win32'
    if sys.platform.startswith('linux') and machine in ('x86_64', 'amd64'):
        return 'linux64'
    raise RuntimeError(f'Google publishes no Chrome for Testing build for {sys.platform} on {machine}.')


def _binary_path(plat: str) -> Path:
    folder = Path(f'chrome-{plat}')
    if plat.startswith('mac-'):
        return folder / 'Google Chrome for Testing.app' / 'Contents' / 'MacOS' / 'Google Chrome for Testing'
    if plat.startswith('win'):
        return folder / 'chrome.exe'
    return folder / 'chrome'


def _extract_zip(archive: Path, dest: Path) -> None:
    """Extract `archive` into `dest`, keeping symlinks and executable bits, and refusing anything that leaves `dest`."""
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            _extract_entry(zf, info, dest)


def _extract_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path) -> None:
    root = dest.resolve()
    target = (dest / info.filename).resolve()
    if not target.is_relative_to(root):
        raise RuntimeError(f'Refusing to extract {info.filename!r} outside {dest}')
    mode = info.external_attr >> 16
    target.parent.mkdir(parents=True, exist_ok=True)
    if stat.S_ISLNK(mode):
        link = zf.read(info).decode()
        if not (target.parent / link).resolve().is_relative_to(root):
            raise RuntimeError(f'Refusing to extract {info.filename!r}, a link out of {dest}')
        target.unlink(missing_ok=True)
        os.symlink(link, target)
    elif info.is_dir():
        target.mkdir(exist_ok=True)
    else:
        with zf.open(info) as src, target.open('wb') as out:
            while chunk := src.read(65536):
                out.write(chunk)
        if mode:
            target.chmod(mode & 0o777)


async def download_chrome_for_testing(
    dest_root: Path,
    *,
    client: httpx.AsyncClient | None = None,
    manifest_url: str = CFT_MANIFEST_URL,
    on_status: Callable[[str], None] = lambda text: None,
) -> Path:
    """Download the current stable Chrome for Testing into `dest_root/VERSION`, and return its executable.

    A version already there is not downloaded again.
    """
    plat = chrome_for_testing_platform()
    async with (
        httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(30.0, read=300.0))
        if client is None
        else nullcontext(client)
    ) as http:
        on_status(f'Checking the current Chrome for Testing ({plat})...')
        response = await http.get(manifest_url)
        response.raise_for_status()
        stable = _Manifest.model_validate_json(response.content).channels.get('Stable')
        url = next((entry.url for entry in stable.downloads.chrome if entry.platform == plat), None) if stable else None
        if stable is None or url is None:
            raise RuntimeError(f'The Chrome for Testing list has no stable download for {plat}.')
        install_dir = dest_root / stable.version
        binary = install_dir / _binary_path(plat)
        if await anyio.Path(binary).is_file():
            return binary
        await anyio.Path(install_dir).mkdir(parents=True, exist_ok=True)
        archive = install_dir / f'chrome-{plat}.zip'
        try:
            on_status(f'Downloading Chrome for Testing {stable.version} ({plat})...')
            async with http.stream('GET', url) as download:
                download.raise_for_status()
                async with await anyio.open_file(archive, 'wb') as out:
                    async for chunk in download.aiter_bytes(65536):
                        await out.write(chunk)
            on_status(f'Extracting Chrome for Testing {stable.version}...')
            await anyio.to_thread.run_sync(partial(_extract_zip, archive, install_dir))
        finally:
            await anyio.Path(archive).unlink(missing_ok=True)
        if not await anyio.Path(binary).is_file():
            raise RuntimeError(f'The Chrome for Testing download has no {_binary_path(plat)}.')
        return binary

"""Download Chrome for Testing, Google's Chrome build for automation, for the `cdp_browser` plugin."""

from __future__ import annotations

import os
import platform
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from pathlib import Path, PurePosixPath

import anyio
import httpx
from pydantic import BaseModel

CFT_MANIFEST_URL = 'https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json'
"""Google's list of the current Chrome for Testing version on each channel, with a download per platform."""

DOWNLOADS = 'https://storage.googleapis.com/chrome-for-testing-public/'
"""Where Google serves Chrome for Testing archives; only the exact archive URL for the version and platform is used."""

MAX_BYTES = 4 << 30
"""The most a download or its extracted install may take, far above Chrome's size, so a bad archive cannot fill the disk."""

VERSION = re.compile(r'[0-9]+(\.[0-9]+){1,3}')
"""A Chrome version, which names the install folder, so it cannot name one outside it."""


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


def _member(name: str) -> PurePosixPath:
    """An archive name or link target as a path below its folder, checked without touching the filesystem."""
    path = PurePosixPath(name.replace('\\', '/'))
    if not path.parts or path.is_absolute() or any(part == '..' or ':' in part for part in path.parts):
        raise RuntimeError(f'Refusing to extract {name!r} outside the download')
    return path


def _extract_zip(archive: Path, dest: Path) -> None:
    """Extract `archive` into `dest`, keeping links and executable bits, and refusing anything that leaves `dest`.

    Names and link targets must stay below their folder without `..`, and nothing is written through a link, so
    every link points inside its own folder wherever `dest` is later moved.
    """
    with zipfile.ZipFile(archive) as zf:
        if sum(info.file_size for info in zf.infolist()) > MAX_BYTES:
            raise RuntimeError('The Chrome for Testing download is too large to extract.')
        for info in zf.infolist():
            _extract_entry(zf, info, dest)


def _extract_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path) -> None:
    parts = _member(info.filename).parts
    target = dest.joinpath(*parts)
    if any(dest.joinpath(*parts[:i]).is_symlink() for i in range(1, len(parts))):
        raise RuntimeError(f'Refusing to extract {info.filename!r} through a link')
    mode = info.external_attr >> 16
    target.parent.mkdir(parents=True, exist_ok=True)
    if info.is_dir():
        target.mkdir(exist_ok=True)
        return
    target.unlink(missing_ok=True)
    if stat.S_ISLNK(mode):
        if info.file_size > 4096:
            raise RuntimeError(f'Refusing {info.filename!r}, a link with an overlong target')
        os.symlink(_member(zf.read(info).decode()), target)
        return
    with zf.open(info) as src, target.open('xb') as out:
        while chunk := src.read(65536):
            out.write(chunk)
    if mode:
        # Only the owner can replace a file Pax later runs.
        target.chmod(mode & 0o755)


def _private_dir(path: Path) -> None:
    """Create `path` for this user alone, and refuse one another user could write to, as Pax runs what is in it."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if sys.platform != 'win32' and (info.st_uid != os.getuid() or info.st_mode & 0o022):
        raise RuntimeError(f'Refusing {path}, which other users can write to.')


def _publish(staged: Path, install_dir: Path, binary: Path) -> None:
    """Move a complete download into place, so only a finished install is ever found there, then drop older versions.

    The move is atomic and never replaces a finished install, whose path another download may already have saved.
    """
    if not (staged / binary).resolve().is_file():
        raise RuntimeError(f'The Chrome for Testing download has no {binary}.')
    try:
        staged.rename(install_dir)
    except OSError:
        if not (install_dir / binary).is_file():
            raise
    for old in install_dir.parent.iterdir():
        # Only a folder holding a Chrome for Testing build, so nothing else under a redirected state folder goes.
        if old != install_dir and VERSION.fullmatch(old.name) and (old / binary).is_file():
            # A Chrome still running on Windows holds its files; a later download removes them.
            shutil.rmtree(old, ignore_errors=True)


async def download_chrome_for_testing(
    dest_root: Path,
    *,
    client: httpx.AsyncClient | None = None,
    manifest_url: str = CFT_MANIFEST_URL,
    on_status: Callable[[str], None] = lambda text: None,
) -> Path:
    """Download the current stable Chrome for Testing into `dest_root/VERSION`, and return its executable.

    A version already there is not downloaded again, in a folder only this user can write to. The archive must come
    from Google's Chrome for Testing storage over HTTPS, without redirects or proxy settings from the environment, and
    is extracted next to its final place and moved there only once complete.
    """
    plat = chrome_for_testing_platform()
    async with (
        httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0), trust_env=False)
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
        if not VERSION.fullmatch(stable.version) or url != f'{DOWNLOADS}{stable.version}/{plat}/chrome-{plat}.zip':
            raise RuntimeError(f'Refusing Chrome for Testing {stable.version!r} from {url!r}.')
        install_dir = dest_root / stable.version
        await anyio.to_thread.run_sync(_private_dir, dest_root)
        if await anyio.Path(install_dir / _binary_path(plat)).is_file():
            return install_dir / _binary_path(plat)
        staging = Path(await anyio.to_thread.run_sync(partial(tempfile.mkdtemp, dir=dest_root, prefix='.download-')))
        try:
            archive = staging / f'chrome-{plat}.zip'
            on_status(f'Downloading Chrome for Testing {stable.version} ({plat})...')
            async with http.stream('GET', url) as download:
                download.raise_for_status()
                async with await anyio.open_file(archive, 'wb') as out:
                    async for chunk in download.aiter_bytes(65536):
                        if await out.tell() + len(chunk) > MAX_BYTES:
                            raise RuntimeError('The Chrome for Testing download is too large.')
                        await out.write(chunk)
            on_status(f'Extracting Chrome for Testing {stable.version}...')
            await anyio.to_thread.run_sync(partial(_extract_zip, archive, staging / 'install'))
            await anyio.to_thread.run_sync(partial(_publish, staging / 'install', install_dir, _binary_path(plat)))
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(partial(shutil.rmtree, staging, ignore_errors=True))
        return install_dir / _binary_path(plat)

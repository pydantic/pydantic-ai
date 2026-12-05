"""The `cdp_browser` plugin's Chrome for Testing download.

Not VCR tests: the download is a large binary archive from Google's storage, so these serve a manifest and small
archives built in the test through `httpx.MockTransport`.
"""

import io
import json
import platform
import stat
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path

import anyio
import httpx
import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai_pax.builtin_plugins import cdp_browser as cdp_browser_module
from pydantic_ai_pax.builtin_plugins.cdp_browser import (
    DOWNLOAD_CHROME,
    CDPBrowserPlugin,
    CDPBrowserSettings,
    CDPBrowserSource,
    download_chrome,
)
from pydantic_ai_pax.builtin_plugins.chrome_download import (
    CFT_MANIFEST_URL,
    chrome_for_testing_platform,
    download_chrome_for_testing,
)
from pydantic_ai_pax.plugins import PluginHost
from tests.pax.dialog_script import Back, Finish, ScriptedDialogs

ZIP_URL = 'https://storage.googleapis.com/chrome-for-testing-public/150.0.1/linux64/chrome-linux64.zip'


def manifest(platform_name: str = 'linux64', version: str = '150.0.1', url: str = ZIP_URL) -> bytes:
    downloads = [{'platform': platform_name, 'url': url}]
    return json.dumps({'channels': {'Stable': {'version': version, 'downloads': {'chrome': downloads}}}}).encode()


def archive(*entries: tuple[str, bytes, int]) -> bytes:
    """A zip of `(name, content, unix mode)` entries, as Chrome for Testing ships them."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as zf:
        for name, content, mode in entries:
            info = zipfile.ZipInfo(name)
            info.external_attr = mode << 16
            zf.writestr(info, content)
    return buffer.getvalue()


CHROME_ZIP = archive(
    ('chrome-linux64/', b'', stat.S_IFDIR | 0o755),
    ('chrome-linux64/chrome', b'#!/bin/sh\n', stat.S_IFREG | 0o777),
    ('chrome-linux64/lib.so', b'', 0),
    ('chrome-linux64/chrome-link', b'chrome', stat.S_IFLNK | 0o777),
)


def client(responses: dict[str, bytes], requested: list[str] | None = None) -> httpx.AsyncClient:
    def handle(request: httpx.Request) -> httpx.Response:
        if requested is not None:
            requested.append(str(request.url))
        body = responses.get(str(request.url))
        return httpx.Response(404) if body is None else httpx.Response(200, content=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


@pytest.fixture
def linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(platform, 'machine', lambda: 'x86_64')


@pytest.mark.parametrize(
    ('system', 'machine', 'expected'),
    [
        ('darwin', 'arm64', 'mac-arm64'),
        ('darwin', 'x86_64', 'mac-x64'),
        ('win32', 'AMD64', 'win64'),
        ('win32', 'x86', 'win32'),
        ('linux', 'x86_64', 'linux64'),
    ],
)
def test_platform(monkeypatch: pytest.MonkeyPatch, system: str, machine: str, expected: str) -> None:
    monkeypatch.setattr(sys, 'platform', system)
    monkeypatch.setattr(platform, 'machine', lambda: machine)
    assert chrome_for_testing_platform() == expected


def test_no_build_for_linux_on_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(platform, 'machine', lambda: 'aarch64')
    with pytest.raises(RuntimeError, match='no Chrome for Testing build for linux on aarch64'):
        chrome_for_testing_platform()


@pytest.mark.usefixtures('linux')
async def test_downloads_and_extracts_the_stable_build_once(tmp_path: Path) -> None:
    requested: list[str] = []
    shown: list[str] = []
    async with client({CFT_MANIFEST_URL: manifest(), ZIP_URL: CHROME_ZIP}, requested) as http:
        binary = await download_chrome_for_testing(tmp_path, client=http, on_status=shown.append)
        assert binary == tmp_path / '150.0.1' / 'chrome-linux64' / 'chrome'
        # Executable, and writable by no one but the owner, whatever mode the archive gave it.
        assert binary.read_bytes() == b'#!/bin/sh\n' and binary.stat().st_mode & 0o777 == 0o755
        assert (binary.parent / 'chrome-link').is_symlink()
        assert sorted(path.name for path in tmp_path.iterdir()) == ['150.0.1'], 'the archive and staging are gone'
        assert shown == [
            'Checking the current Chrome for Testing (linux64)...',
            'Downloading Chrome for Testing 150.0.1 (linux64)...',
            'Extracting Chrome for Testing 150.0.1...',
        ]
        assert await download_chrome_for_testing(tmp_path, client=http) == binary
    assert requested == [CFT_MANIFEST_URL, ZIP_URL, CFT_MANIFEST_URL]


@pytest.mark.usefixtures('linux')
@pytest.mark.parametrize(
    ('entries', 'error'),
    [
        ((('../escape', b'x', stat.S_IFREG | 0o644),), "Refusing to extract '../escape'"),
        ((('chrome-linux64/out', b'../../../etc', stat.S_IFLNK | 0o777),), 'a link out of'),
        (
            (
                # Inside the download when extracted, until a later entry makes `next` lead out of it.
                ('chrome-linux64/out', b'next/x', stat.S_IFLNK | 0o777),
                ('chrome-linux64/next', b'../../..', stat.S_IFLNK | 0o777),
            ),
            'a link out of',
        ),
        ((('chrome-linux64/other', b'x', stat.S_IFREG | 0o644),), 'has no chrome-linux64/chrome'),
    ],
)
async def test_an_archive_that_leaves_its_folder_or_lacks_chrome_is_refused(
    tmp_path: Path, entries: tuple[tuple[str, bytes, int], ...], error: str
) -> None:
    async with client({CFT_MANIFEST_URL: manifest(), ZIP_URL: archive(*entries)}) as http:
        with pytest.raises(RuntimeError, match=error):
            await download_chrome_for_testing(tmp_path / 'dest', client=http)
    assert not (tmp_path / 'escape').exists()
    # Nothing is left to be taken for a finished install next time.
    assert list((tmp_path / 'dest').iterdir()) == []


@pytest.mark.usefixtures('linux')
async def test_a_list_without_this_platform_or_unreachable_fails(tmp_path: Path) -> None:
    async with client({CFT_MANIFEST_URL: manifest(platform_name='mac-arm64')}) as http:
        with pytest.raises(RuntimeError, match='no stable download for linux64'):
            await download_chrome_for_testing(tmp_path, client=http)
    async with client({}) as http:
        with pytest.raises(httpx.HTTPStatusError):
            await download_chrome_for_testing(tmp_path, client=http)


@pytest.mark.usefixtures('linux')
@pytest.mark.parametrize(
    'listed',
    [
        {'version': '../../escape'},
        {'url': 'http://storage.googleapis.com/chrome-for-testing-public/150.0.1/linux64/chrome-linux64.zip'},
        {'url': 'https://elsewhere.example/chrome-linux64.zip'},
    ],
)
async def test_a_version_or_download_outside_googles_storage_is_refused(tmp_path: Path, listed: dict[str, str]) -> None:
    requested: list[str] = []
    async with client({CFT_MANIFEST_URL: manifest(**listed)}, requested) as http:
        with pytest.raises(RuntimeError, match='Refusing Chrome for Testing'):
            await download_chrome_for_testing(tmp_path, client=http)
    assert requested == [CFT_MANIFEST_URL]


def _source(saved: list[dict[str, JsonValue]]) -> CDPBrowserSource[None]:
    host = PluginHost[None](
        name='cdp_browser', console=Console(file=io.StringIO()), settings={}, save_settings=saved.append
    )
    menu = CDPBrowserPlugin(host, host.settings(CDPBrowserSettings)).settings_menu()
    assert DOWNLOAD_CHROME in menu.actions
    return CDPBrowserSource[None](host)


@pytest.mark.usefixtures('linux')
async def test_the_menu_row_downloads_and_saves_the_chrome_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: list[dict[str, JsonValue]] = []
    source = _source(saved)
    row = next(row for row in source.rows() if row.key == DOWNLOAD_CHROME)
    assert source.current(row) == 'install (linux64)'
    assert source.reset(row) == 'Nothing to reset.'

    async def fake_download(dest: Path, *, on_status: Callable[[str], None]) -> Path:
        assert dest == tmp_path / 'state' / 'pydantic-ai-pax' / 'chrome-for-testing'
        return dest / 'chrome'

    monkeypatch.setattr(cdp_browser_module, 'download_chrome_for_testing', fake_download)
    dialogs = ScriptedDialogs([Finish()])
    messages = await download_chrome(source, dialogs)
    assert messages[0].startswith('Downloaded Chrome for Testing to ')
    assert saved[-1]['chrome_path'] == str(tmp_path / 'state' / 'pydantic-ai-pax' / 'chrome-for-testing' / 'chrome')
    assert dialogs.asked[0].title == 'Download Chrome'


@pytest.mark.usefixtures('linux')
async def test_the_menu_row_reports_a_failed_or_cancelled_download(monkeypatch: pytest.MonkeyPatch) -> None:
    saved: list[dict[str, JsonValue]] = []
    source = _source(saved)

    async def failing(dest: Path, *, on_status: Callable[[str], None]) -> Path:
        raise httpx.ConnectError('offline')

    monkeypatch.setattr(cdp_browser_module, 'download_chrome_for_testing', failing)
    assert await download_chrome(source, ScriptedDialogs([Finish()])) == ['Download failed: offline']

    async def slow(dest: Path, *, on_status: Callable[[str], None]) -> Path:
        on_status('Downloading...')
        await anyio.sleep_forever()
        # The dialog cancels the wait before the download ends.
        raise AssertionError('cancelled before this')  # pragma: no cover

    monkeypatch.setattr(cdp_browser_module, 'download_chrome_for_testing', slow)
    assert await download_chrome(source, ScriptedDialogs([Back()])) == ['Download cancelled.']
    assert saved == []


def test_the_menu_row_on_a_system_without_a_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(platform, 'machine', lambda: 'aarch64')
    source = _source([])
    row = next(row for row in source.rows() if row.key == DOWNLOAD_CHROME)
    assert source.current(row) == 'not available on this system'


async def test_the_menu_row_refuses_on_a_system_without_a_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(platform, 'machine', lambda: 'aarch64')
    messages = await download_chrome(_source([]), ScriptedDialogs([]))
    assert messages == ['Google publishes no Chrome for Testing build for linux on aarch64.']

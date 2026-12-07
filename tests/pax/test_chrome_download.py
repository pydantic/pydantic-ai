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
from collections.abc import AsyncIterator, Callable
from functools import partial
from pathlib import Path

import anyio
import httpx
import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai_pax.builtin_plugins import cdp_browser as cdp_browser_module, chrome_download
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
            zf.writestr(info, content, zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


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


@pytest.mark.parametrize(
    ('system', 'machine', 'plat', 'name'),
    [
        ('linux', 'x86_64', 'linux64', 'chrome'),
        ('darwin', 'arm64', 'mac-arm64', 'Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing'),
        ('win32', 'AMD64', 'win64', 'chrome.exe'),
    ],
)
async def test_downloads_and_extracts_the_stable_build_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: str, machine: str, plat: str, name: str
) -> None:
    monkeypatch.setattr(sys, 'platform', system)
    monkeypatch.setattr(platform, 'machine', lambda: machine)
    url = f'https://storage.googleapis.com/chrome-for-testing-public/150.0.1/{plat}/chrome-{plat}.zip'
    zipped = archive(
        (f'chrome-{plat}/', b'', stat.S_IFDIR | 0o755),
        (f'chrome-{plat}/{name}', b'#!/bin/sh\n', stat.S_IFREG | 0o777),
        (f'chrome-{plat}/lib.so', b'', 0),
        (f'chrome-{plat}/chrome-link', b'lib.so', stat.S_IFLNK | 0o777),
    )
    requested: list[str] = []
    shown: list[str] = []
    async with client({CFT_MANIFEST_URL: manifest(plat, url=url), url: zipped}, requested) as http:
        binary = await download_chrome_for_testing(tmp_path, client=http, on_status=shown.append)
        assert binary == tmp_path / '150.0.1' / f'chrome-{plat}' / name
        # Executable, and writable by no one but the owner, whatever mode the archive gave it.
        assert binary.read_bytes() == b'#!/bin/sh\n' and binary.stat().st_mode & 0o777 == 0o755
        assert (tmp_path / '150.0.1' / f'chrome-{plat}' / 'chrome-link').is_symlink()
        assert sorted(path.name for path in tmp_path.iterdir()) == ['150.0.1'], 'the archive and staging are gone'
        assert shown == [
            f'Checking the current Chrome for Testing ({plat})...',
            f'Downloading Chrome for Testing 150.0.1 ({plat})...',
            'Extracting Chrome for Testing 150.0.1...',
        ]
        assert await download_chrome_for_testing(tmp_path, client=http) == binary
    assert requested == [CFT_MANIFEST_URL, url, CFT_MANIFEST_URL]


@pytest.mark.usefixtures('linux')
@pytest.mark.parametrize(
    ('entries', 'error'),
    [
        ((('../escape', b'x', stat.S_IFREG | 0o644),), "Refusing to extract '../escape' outside"),
        ((('/abs', b'x', stat.S_IFREG | 0o644),), "Refusing to extract '/abs' outside"),
        ((('C:/x', b'x', stat.S_IFREG | 0o644),), "Refusing to extract 'C:/x' outside"),
        ((('./', b'', stat.S_IFDIR | 0o755),), "Refusing to extract './' outside"),
        (
            (('chrome-linux64/out', b'../../../etc', stat.S_IFLNK | 0o777),),
            "Refusing to extract '../../../etc' outside",
        ),
        # A link that steps out and back in would point elsewhere once the install is moved into place.
        ((('chrome-linux64/out', b'../chrome-linux64/x', stat.S_IFLNK | 0o777),), 'outside'),
        ((('chrome-linux64/out', b'/etc', stat.S_IFLNK | 0o777),), "Refusing to extract '/etc' outside"),
        (
            (
                ('chrome-linux64/next', b'sub', stat.S_IFLNK | 0o777),
                ('chrome-linux64/next/x', b'x', stat.S_IFREG | 0o644),
            ),
            "Refusing to extract 'chrome-linux64/next/x' through a link",
        ),
        ((('chrome-linux64/other', b'x', stat.S_IFREG | 0o644),), 'has no chrome-linux64/chrome'),
        ((('chrome-linux64/out', b'x' * 4097, stat.S_IFLNK | 0o777),), 'overlong target'),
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
async def test_a_file_replacing_a_link_is_not_written_through_it(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match='Duplicate name'):
        zipped = archive(
            ('chrome-linux64/chrome', b'link', stat.S_IFLNK | 0o777),
            ('chrome-linux64/link', b'', 0),
            ('chrome-linux64/chrome', b'#!/bin/sh\n', stat.S_IFREG | 0o755),
        )
    async with client({CFT_MANIFEST_URL: manifest(), ZIP_URL: zipped}) as http:
        binary = await download_chrome_for_testing(tmp_path, client=http)
    assert not binary.is_symlink() and (binary.parent / 'link').read_bytes() == b''


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX permissions')
@pytest.mark.usefixtures('linux')
async def test_a_download_folder_others_can_write_to_is_refused(tmp_path: Path) -> None:
    shared = tmp_path / 'shared'
    (shared / '150.0.1' / 'chrome-linux64').mkdir(parents=True)
    (shared / '150.0.1' / 'chrome-linux64' / 'chrome').write_bytes(b'planted')
    shared.chmod(0o777)
    requested: list[str] = []
    async with client({CFT_MANIFEST_URL: manifest()}, requested) as http:
        with pytest.raises(RuntimeError, match='which other users can write to'):
            await download_chrome_for_testing(shared, client=http)
    assert requested == [CFT_MANIFEST_URL]


@pytest.mark.usefixtures('linux')
async def test_a_cancelled_download_leaves_nothing_behind(tmp_path: Path) -> None:
    started = anyio.Event()

    async def stream() -> AsyncIterator[bytes]:
        yield b'partial'
        started.set()
        await anyio.sleep_forever()
        # Cancelled while waiting for the rest.
        yield b''  # pragma: no cover

    def handle(request: httpx.Request) -> httpx.Response:
        return (
            httpx.Response(200, content=manifest())
            if str(request.url) == CFT_MANIFEST_URL
            else httpx.Response(200, content=stream())
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http, anyio.create_task_group() as tg:
        tg.start_soon(partial(download_chrome_for_testing, tmp_path, client=http))
        await started.wait()
        tg.cancel_scope.cancel()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures('linux')
async def test_an_oversized_download_or_archive_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zipped = archive(('chrome-linux64/chrome', b'\0' * 10000, stat.S_IFREG | 0o755))
    monkeypatch.setattr(chrome_download, 'MAX_BYTES', 5)
    async with client({CFT_MANIFEST_URL: manifest(), ZIP_URL: zipped}) as http:
        with pytest.raises(RuntimeError, match='too large'):
            await download_chrome_for_testing(tmp_path, client=http)
    monkeypatch.setattr(chrome_download, 'MAX_BYTES', len(zipped))
    async with client({CFT_MANIFEST_URL: manifest(), ZIP_URL: zipped}) as http:
        with pytest.raises(RuntimeError, match='too large to extract'):
            await download_chrome_for_testing(tmp_path, client=http)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures('linux')
async def test_a_new_version_replaces_older_ones(tmp_path: Path) -> None:
    url = ZIP_URL.replace('150.0.1', '150.0.2')
    zipped = archive(('chrome-linux64/chrome', b'#!/bin/sh\n', stat.S_IFREG | 0o755))
    async with client({CFT_MANIFEST_URL: manifest(version='150.0.2', url=url), url: zipped}) as http:
        await anyio.Path(tmp_path / '150.0.1' / 'chrome-linux64').mkdir(parents=True)
        await anyio.Path(tmp_path / '150.0.1' / 'chrome-linux64' / 'chrome').write_bytes(b'old')
        # Version-named, but not a Chrome for Testing build, so it stays.
        await anyio.Path(tmp_path / '3.12.1').mkdir()
        await download_chrome_for_testing(tmp_path, client=http)
    assert sorted(path.name for path in tmp_path.iterdir()) == ['150.0.2', '3.12.1']


def test_publishing_keeps_an_install_another_download_finished(tmp_path: Path) -> None:
    binary = Path('chrome-linux64/chrome')
    for folder, content in (('150.0.1', b'saved'), ('staged', b'later')):
        (tmp_path / folder / binary).parent.mkdir(parents=True)
        (tmp_path / folder / binary).write_bytes(content)
    publish = chrome_download._publish  # pyright: ignore[reportPrivateUsage]
    publish(tmp_path / 'staged', tmp_path / '150.0.1', binary)
    assert (tmp_path / '150.0.1' / binary).read_bytes() == b'saved'
    # A folder in the way that is not a finished install is reported, not replaced.
    (tmp_path / '150.0.1' / binary).rename(tmp_path / '150.0.1' / 'other')
    with pytest.raises(OSError):
        publish(tmp_path / 'staged', tmp_path / '150.0.1', binary)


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
        {'url': 'https://storage.googleapis.com/chrome-for-testing-public/../other/150.0.1/linux64/chrome-linux64.zip'},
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

    for error in (httpx.ConnectError('offline'), zipfile.BadZipFile('not a zip file'), ValueError('bad list')):

        async def failing(dest: Path, *, on_status: Callable[[str], None], error: Exception = error) -> Path:
            raise error

        monkeypatch.setattr(cdp_browser_module, 'download_chrome_for_testing', failing)
        assert await download_chrome(source, ScriptedDialogs([Finish()])) == [f'Download failed: {error}']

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

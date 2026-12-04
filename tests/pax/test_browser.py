"""A command-line browser opener must not print over Pax's display.

The openers here are real shell scripts run through `$BROWSER`, as VS Code's remote terminal sets it up:
what is under test is which of Pax's file descriptors the opener process inherits.
"""

import os
import subprocess
import sys
import webbrowser
from pathlib import Path

import pytest

from pydantic_ai_pax.ui.browser import _resolve_browser_program, open_browser

POSIX_ONLY = pytest.mark.skipif(sys.platform == 'win32', reason='the fake openers are POSIX shell scripts')

URL = 'https://example.com/sign-in'
NOISE = 'echo "(node:1) [DEP0169] DeprecationWarning: url.parse() behavior is not standardized" >&2\necho "opening $1"'


@pytest.fixture(autouse=True)
def fresh_webbrowser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `webbrowser` read the browsers and `$BROWSER` set by each test, instead of what it cached first."""
    for name in ('BROWSER', 'DISPLAY', 'WAYLAND_DISPLAY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(webbrowser, '_tryorder', None)
    monkeypatch.setattr(webbrowser, '_browsers', {})


@pytest.fixture
def opened(tmp_path: Path) -> Path:
    """Where the fake opener writes the URL it was given."""
    return tmp_path / 'opened'


def use_opener(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: str, *, background: bool = False) -> None:
    script = tmp_path / 'opener'
    script.write_text(f'#!/bin/sh\n{body}\n', encoding='utf-8')
    script.chmod(0o755)
    # `webbrowser` runs a `$BROWSER` command ending in `&` in the background, as it does `xdg-open`.
    monkeypatch.setenv('BROWSER', f'{script} %s &' if background else str(script))


@POSIX_ONLY
def test_opener_output_stays_off_the_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, opened: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    use_opener(monkeypatch, tmp_path, f'{NOISE}\necho "$1" > {opened}')
    assert open_browser(URL) is True
    assert opened.read_text(encoding='utf-8') == f'{URL}\n'
    assert capfd.readouterr() == ('', '')


# Like `webbrowser`'s own background openers, Pax leaves the opener running and lets its `Popen` go.
@POSIX_ONLY
@pytest.mark.filterwarnings('ignore:subprocess .* is still running:ResourceWarning')
def test_background_opener_output_stays_off_the_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, opened: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # A FIFO: reading it waits until the opener, having printed its noise, writes the URL.
    os.mkfifo(opened)
    use_opener(monkeypatch, tmp_path, f'{NOISE}\necho "$1" > {opened}\nexec sleep 1', background=True)
    assert open_browser(URL) is True
    assert opened.read_text(encoding='utf-8') == f'{URL}\n'
    assert capfd.readouterr() == ('', '')


@POSIX_ONLY
def test_failing_opener_reports_not_opened(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    use_opener(monkeypatch, tmp_path, f'{NOISE}\nexit 1')
    assert open_browser(URL) is False
    assert capfd.readouterr() == ('', '')


@POSIX_ONLY
def test_option_like_url_is_not_passed_to_the_opener(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, opened: Path
) -> None:
    use_opener(monkeypatch, tmp_path, f'echo "$1" > {opened}')
    assert open_browser(' --help') is False
    assert not opened.exists()


def test_missing_opener_reports_not_opened(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('BROWSER', str(tmp_path / 'missing'))
    assert open_browser(URL) is False


def test_no_browser_reports_not_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(webbrowser, '_tryorder', [])
    assert open_browser(URL) is False


def test_other_browsers_open_through_webbrowser() -> None:
    urls: list[str] = []

    class Recording(webbrowser.BaseBrowser):
        def open(self, url: str, new: int = 0, autoraise: bool = True) -> bool:
            urls.append(url)
            return True

    webbrowser.register('recording', None, Recording(), preferred=True)
    assert open_browser(URL) is True
    assert urls == [URL]


def test_windows_bare_browser_resolves_only_from_absolute_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cwd_dir = tmp_path / 'repo'
    path_dir = tmp_path / 'bin'
    rel_dir = Path('relative-bin')
    cwd_dir.mkdir()
    path_dir.mkdir()

    cwd_exe = cwd_dir / 'firefox.exe'
    cwd_exe.write_text('', encoding='utf-8')
    cwd_exe.chmod(0o755)
    path_exe = path_dir / 'firefox.exe'
    path_exe.write_text('', encoding='utf-8')
    path_exe.chmod(0o755)

    monkeypatch.chdir(cwd_dir)

    assert (
        _resolve_browser_program(
            'firefox',
            environ={'PATH': os.pathsep.join(['', '.', str(rel_dir)]), 'PATHEXT': '.exe'},
            windows=True,
        )
        is None
    )
    assert _resolve_browser_program(
        'firefox',
        environ={'PATH': os.pathsep.join(['', '.', str(path_dir)]), 'PATHEXT': '.exe'},
        windows=True,
    ) == str(path_exe)

    # `open_browser` passes the resolved absolute path (or returns False when absent from absolute PATH).
    monkeypatch.setenv('BROWSER', 'firefox')
    monkeypatch.setenv('PATHEXT', '.exe')
    monkeypatch.setenv('PATH', os.pathsep.join(['', '.']))
    monkeypatch.setattr('pydantic_ai_pax.ui.browser.sys.platform', 'win32')

    spawned: list[list[str]] = []

    def fake_popen(cmd: list[str], **_kwargs: object) -> object:
        spawned.append(cmd)
        raise AssertionError('Popen must not run for unresolved bare browser on Windows')

    monkeypatch.setattr(subprocess, 'Popen', fake_popen)
    assert open_browser(URL) is False
    assert spawned == []

    monkeypatch.setenv('PATH', os.pathsep.join(['', '.', str(path_dir)]))

    class FakeProc:
        def poll(self) -> int | None:
            return None

        def wait(self) -> int:
            return 0

    def record_popen(cmd: list[str], **_kwargs: object) -> FakeProc:
        spawned.append(cmd)
        return FakeProc()

    monkeypatch.setattr(subprocess, 'Popen', record_popen)
    assert open_browser(URL) is True
    assert spawned == [[str(path_exe), URL]]

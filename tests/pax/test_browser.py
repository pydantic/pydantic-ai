"""A command-line browser opener must not print over Pax's display.

The openers here are real shell scripts run through `$BROWSER`, as VS Code's remote terminal sets it up:
what is under test is which of Pax's file descriptors the opener process inherits.
"""

import os
import subprocess
import sys
import webbrowser
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import pytest

from pydantic_ai_pax.runtime.processes import program_executable
from pydantic_ai_pax.ui import browser
from pydantic_ai_pax.ui.browser import open_browser
from tests.pax.planted_programs import plant_programs, simulate_windows_webbrowser

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='the fake openers are POSIX shell scripts')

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


def test_opener_output_stays_off_the_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, opened: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    use_opener(monkeypatch, tmp_path, f'{NOISE}\necho "$1" > {opened}')
    assert open_browser(URL) is True
    assert opened.read_text(encoding='utf-8') == f'{URL}\n'
    assert capfd.readouterr() == ('', '')


# Like `webbrowser`'s own background openers, Pax leaves the opener running and lets its `Popen` go.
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


def test_failing_opener_reports_not_opened(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    use_opener(monkeypatch, tmp_path, f'{NOISE}\nexit 1')
    assert open_browser(URL) is False
    assert capfd.readouterr() == ('', '')


@pytest.mark.parametrize(
    'browsers',
    [
        pytest.param(None, id='default-browser-fails'),
        pytest.param(('missing-browser', 'firefox'), id='first-of-BROWSER-is-missing'),
        pytest.param(('windows-default', 'firefox'), id='windows-default-listed-in-BROWSER-fails'),
    ],
)
def test_no_fallback_browser_comes_from_the_working_directory_on_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browsers: tuple[str, ...] | None
) -> None:
    """When a browser fails on Windows, `webbrowser.open` goes on to the next one, which it starts by bare name.

    Simulated on POSIX: `webbrowser` registers its browsers as on Windows, the only one it finds is a file in the
    working directory, Windows' default browser fails, and `Popen` records the program it is handed instead of
    starting a process.
    """
    handed: list[str] = []

    class FailingDefault(webbrowser.BaseBrowser):
        def open(self, url: str, new: int = 0, autoraise: bool = True) -> bool:
            return False

    def popen(argv: list[str], **kwargs: object) -> NoReturn:
        handed.append(argv[0])
        raise FileNotFoundError('the test starts no process')

    monkeypatch.chdir(tmp_path)
    (tmp_path / 'firefox.exe').touch()
    if browsers is not None:
        monkeypatch.setenv('BROWSER', os.pathsep.join(browsers))
    simulate_windows_webbrowser(monkeypatch, FailingDefault)
    monkeypatch.setattr(subprocess, 'Popen', popen)
    monkeypatch.setattr('pydantic_ai_pax.ui.browser.sys', SimpleNamespace(platform='win32', audit=sys.audit))
    assert open_browser(URL) is False
    assert 'firefox' not in handed, handed


def test_a_working_default_browser_on_windows_opens_the_link(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The first browser opens the link itself, and nothing in the working directory is started.

    Simulated on POSIX as above, with a default browser that succeeds.
    """
    opened: list[str] = []
    started: list[object] = []

    class WorkingDefault(webbrowser.BaseBrowser):
        def open(self, url: str, new: int = 0, autoraise: bool = True) -> bool:
            opened.append(url)
            return True

    monkeypatch.chdir(tmp_path)
    (tmp_path / 'firefox.exe').touch()
    simulate_windows_webbrowser(monkeypatch, WorkingDefault)
    monkeypatch.setattr(subprocess, 'Popen', started.append)
    monkeypatch.setattr('pydantic_ai_pax.ui.browser.sys', SimpleNamespace(platform='win32', audit=sys.audit))
    assert open_browser(URL) is True
    assert opened == [URL]
    assert started == []


@pytest.mark.parametrize('name', ['opener', 'C:opener'])
def test_a_browser_on_windows_comes_from_path_never_the_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    """Windows starts a bare `$BROWSER` from the current directory before `PATH`, so a repository could supply it.

    A drive alone is no folder: Windows reads `C:opener` from that drive's working directory.

    Simulated on POSIX: the lookup runs as on Windows, and `Popen` records the program it is handed instead of
    starting a process.
    """
    _, trusted = plant_programs(tmp_path, monkeypatch, 'opener.exe')
    handed: list[str] = []

    def popen(argv: list[str], **kwargs: object) -> NoReturn:
        handed.append(argv[0])
        raise OSError('the test starts no process')

    webbrowser.register('opener', None, webbrowser.GenericBrowser(name), preferred=True)
    monkeypatch.setattr(browser, 'program_executable', partial(program_executable, windows=True))
    monkeypatch.setattr(browser.subprocess, 'Popen', popen)
    assert open_browser(URL) is False
    assert handed == [str(trusted.resolve() / 'opener.exe')]
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.')))
    assert open_browser(URL) is False
    assert len(handed) == 1, 'a browser missing from PATH is never taken from the working directory'


def test_a_remote_controlled_browser_off_windows_opens_through_webbrowser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off Windows the lookup keeps the bare name, so `webbrowser.open` handles a `UnixBrowser` and its fallbacks."""
    opened: list[str] = []

    def webbrowser_open(url: str) -> bool:
        opened.append(url)
        return True

    monkeypatch.setenv('BROWSER', 'firefox')
    webbrowser.register('firefox', None, webbrowser.Mozilla('firefox'), preferred=True)
    monkeypatch.setattr(browser, 'program_executable', partial(program_executable, windows=False))
    monkeypatch.setattr(webbrowser, 'open', webbrowser_open)
    assert open_browser(URL) is True
    assert opened == [URL]


@pytest.mark.parametrize('name', ['MicrosoftEdge.exe', 'C:MicrosoftEdge.exe'])
def test_a_remote_controlled_browser_on_windows_comes_from_path_never_the_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    """`webbrowser` on Windows registers `BROWSER=microsoft-edge` as a `UnixBrowser` with a bare program name.

    A drive alone is no folder: Windows reads `C:MicrosoftEdge.exe` from that drive's working directory.

    Simulated on POSIX: the browser is registered as it is on Windows, and `Popen` records the program it is handed
    instead of starting a process.
    """
    _, trusted = plant_programs(tmp_path, monkeypatch, 'MicrosoftEdge.exe')
    handed: list[str] = []

    class Edge(webbrowser.UnixBrowser):
        """`webbrowser.Edge`, which Python 3.11 lacks."""

        remote_action = ''

    def popen(argv: list[str], **kwargs: object) -> NoReturn:
        handed.append(argv[0])
        raise OSError('the test starts no process')

    monkeypatch.setenv('BROWSER', 'microsoft-edge')
    webbrowser.register('microsoft-edge', None, Edge(name), preferred=True)
    monkeypatch.setattr(browser, 'program_executable', partial(program_executable, windows=True))
    monkeypatch.setattr(browser.subprocess, 'Popen', popen)
    assert open_browser(URL) is False
    assert handed == [str(trusted.resolve() / 'MicrosoftEdge.exe')]
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.')))
    assert open_browser(URL) is False
    assert len(handed) == 1, 'a browser missing from PATH is never taken from the working directory'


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


def test_a_browser_that_raises_reports_not_opened() -> None:
    """Not a VCR test: no HTTP request runs; the claim is local browser-error handling."""

    class Broken(webbrowser.BaseBrowser):
        def open(self, url: str, new: int = 0, autoraise: bool = True) -> bool:
            raise webbrowser.Error('could not locate runnable browser')

    webbrowser.register('broken', None, Broken(), preferred=True)
    assert open_browser(URL) is False

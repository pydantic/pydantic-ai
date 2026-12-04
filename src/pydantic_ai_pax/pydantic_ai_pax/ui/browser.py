"""Open links in the user's browser without letting the opener print over the terminal UI."""

import os
import subprocess
import sys
import webbrowser
from collections.abc import Mapping


def _resolve_browser_program(
    program: str,
    *,
    environ: Mapping[str, str] = os.environ,
    windows: bool = sys.platform == 'win32',
) -> str | None:
    """Resolve a bare browser command name against absolute `PATH` entries on Windows.

    On Windows, `CreateProcessW` searches the working directory before `PATH` for a bare program
    name, and `shutil.which` also prepends `os.curdir`. Walking `PATH` explicitly and skipping
    relative entries (including `''` and `'.'`) prevents a repository file like `firefox.exe` from
    shadowing an installed browser.
    """
    if not windows or '/' in program or '\\' in program or os.path.splitdrive(program)[0]:
        return program

    raw_extensions = [ext for ext in environ.get('PATHEXT', '.EXE').split(os.pathsep) if ext]
    has_pathext = os.path.splitext(program)[1].lower() in {ext.lower() for ext in raw_extensions}
    suffixes = ('',) if has_pathext else ('', *raw_extensions)

    for directory in environ.get('PATH', '').split(os.pathsep):
        if not os.path.isabs(directory):
            continue
        for suffix in suffixes:
            candidate = os.path.join(directory, f'{program}{suffix}')
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def open_browser(url: str) -> bool:
    """Open `url` like `webbrowser.open`, but discard the output of a command-line opener.

    `$BROWSER` and `xdg-open` run as plain commands that share Pax's terminal, so whatever they print
    lands on top of the display: VS Code's remote `$BROWSER` helper, for one, is a Node script that prints
    deprecation warnings. Those commands run here with their streams sent to `os.devnull`; every other
    browser (macOS, Windows, and the GUI browsers `webbrowser` drives itself) opens through
    `webbrowser.open` as before.

    Returns whether the browser opened, as `webbrowser.open` does.
    """
    try:
        browser = webbrowser.get()
    except webbrowser.Error:
        return False
    if not isinstance(browser, webbrowser.GenericBrowser):
        return webbrowser.open(url)

    sys.audit('webbrowser.open', url)
    # Like `webbrowser`'s own check in recent Python releases: a URL that starts with `-` would reach the command
    # as an option.
    if url.lstrip().startswith('-'):
        return False
    executable = _resolve_browser_program(browser.name)
    if executable is None:
        return False
    background = isinstance(browser, webbrowser.BackgroundBrowser)
    try:
        process = subprocess.Popen(
            [executable, *(arg.replace('%s', url) for arg in browser.args)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=background,
        )
    except OSError:
        return False
    # Mirrors `BackgroundBrowser.open` and `GenericBrowser.open`: a background opener counts as opened if it is
    # still running right after launch, a foreground one if it exits cleanly.
    return process.poll() is None if background else process.wait() == 0

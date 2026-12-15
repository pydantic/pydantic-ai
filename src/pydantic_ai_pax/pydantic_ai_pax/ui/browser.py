"""Open links in the user's browser without letting the opener print over the terminal UI, and PKCE for browser sign-ins."""

import base64
import copy
import hashlib
import secrets
import subprocess
import sys
import webbrowser

from pydantic_ai_pax.runtime.processes import program_executable


def open_browser(url: str) -> bool:
    """Open `url` like `webbrowser.open`, but discard the output of a command-line opener.

    `$BROWSER` and `xdg-open` run as plain commands that share Pax's terminal, so whatever they print lands on
    top of the display: VS Code's remote `$BROWSER` helper, for one, is a Node script that prints deprecation
    warnings. Those commands run here with their streams sent to `os.devnull`; every other browser (macOS,
    Windows's default, and the GUI browsers `webbrowser` drives itself) opens through `webbrowser`. On Windows,
    only the first browser in `webbrowser`'s order is tried, and one that `webbrowser` would start by bare name,
    such as `$BROWSER=microsoft-edge`, gets its program from `PATH`.

    Returns whether the browser opened, as `webbrowser.open` does, and `False` where it would raise `webbrowser.Error`.
    """
    try:
        return _open(url)
    except webbrowser.Error:
        return False


def _open(url: str) -> bool:
    browser = webbrowser.get()
    if isinstance(browser, webbrowser.UnixBrowser):
        try:
            program = program_executable(browser.name)
            if program != browser.name:
                resolved = copy.copy(browser)
                resolved.name = program
                # Not `webbrowser.open`, which goes on to other browsers by their bare names.
                return resolved.open(url)
        except OSError:
            return False
    if not isinstance(browser, webbrowser.GenericBrowser):
        # On Windows, `webbrowser.open` goes on from a failed browser to others by bare name, which Windows
        # can start from the working directory.
        return browser.open(url) if sys.platform == 'win32' else webbrowser.open(url)

    sys.audit('webbrowser.open', url)
    # Like `webbrowser`'s own check in recent Python releases: a URL that starts with `-` would reach the command
    # as an option.
    if url.lstrip().startswith('-'):
        return False
    background = isinstance(browser, webbrowser.BackgroundBrowser)
    try:
        process = subprocess.Popen(
            [program_executable(browser.name), *(arg.replace('%s', url) for arg in browser.args)],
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


def pkce_pair() -> tuple[str, str]:
    """A fresh PKCE code verifier and its S256 challenge, for flows that do not use core's `OAuthFlow`."""
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode('ascii')).digest()).rstrip(b'=').decode()
    return verifier, challenge

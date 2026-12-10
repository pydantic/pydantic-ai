"""Terminal emulator escape sequences: OSC 0 titles, OSC 9 notifications, and OSC 9;4 progress."""

import os
import re
from collections.abc import Mapping
from enum import IntEnum

from rich.console import Console

_CONTROL = re.compile(r'[\x00-\x1f\x7f-\x9f]')
_DIGITS = re.compile(r'\d+')
_TERM_FEATURE = re.compile(r'[A-Z][a-z0-9]*')
# Kitty is left to explicit `progress='on'`: older versions show notifications or ignore it, and it exports no version.
_PROGRESS_TERMINALS = frozenset({'ghostty', 'wezterm', 'vscode', 'mintty', 'warpterminal'})
_ITERM_NAMES = frozenset({'iterm.app', 'iterm2'})
_ITERM_MIN_VERSION = (3, 6, 6)

SAVE_TITLE = '\x1b[22;0t'
"""Push the terminal's current window/tab title onto its title stack."""
RESTORE_TITLE = '\x1b[23;0t'
"""Pop the terminal's previous window/tab title from its title stack."""


class ProgressState(IntEnum):
    """ConEmu / OSC 9;4 tab progress states."""

    CLEAR = 0
    NORMAL = 1
    ERROR = 2
    INDETERMINATE = 3
    PAUSED = 4


def terminal_writable(console: Console) -> bool:
    """Whether OSC sequences written to `console` reach a terminal that parses them.

    Excludes redirected output, headless consoles, sessions the terminal does not show, `TERM=dumb`, and legacy
    Windows consoles. Checks `console.file.isatty()` rather than `Console.is_terminal`, which `FORCE_COLOR` enables
    even on piped output.
    """
    return console.file.isatty() and not console.is_dumb_terminal and not console.legacy_windows


def write_terminal_osc(console: Console, sequence: str) -> bool:
    """Write `sequence` to `console.file` when it reaches a VT-capable terminal; return whether it was written."""
    if not terminal_writable(console):
        return False
    try:
        console.file.write(sequence)
        console.file.flush()
    except OSError:
        return False
    return True


def sanitize_osc_text(text: str, *, limit: int) -> str:
    """Strip control characters and collapse whitespace so untrusted text cannot terminate an OSC sequence."""
    return ' '.join(_CONTROL.sub(' ', text).split())[:limit]


def tmux_passthrough(sequence: str) -> str:
    """Wrap `sequence` in tmux DCS passthrough so it reaches the outer terminal when `allow-passthrough` is on."""
    return '\x1bPtmux;' + sequence.replace('\x1b', '\x1b\x1b') + '\x1b\\'


def osc_notification(text: str, *, env: Mapping[str, str] | None = None) -> str:
    """Format an OSC 9 terminal notification, wrapped in tmux passthrough inside tmux."""
    body = sanitize_osc_text(text, limit=200)
    # A payload starting with `4;` would be parsed by ConEmu-compatible terminals as OSC 9;4 progress.
    if body.startswith('4;'):
        body = f'Pax: {body}'
    sequence = f'\x1b]9;{body}\x07'
    environ = os.environ if env is None else env
    return tmux_passthrough(sequence) if environ.get('TMUX') else sequence


def osc_title(text: str) -> str:
    """Format an OSC 0 tab/window title, sent unwrapped so tmux names the pane and relays via `set-titles`."""
    return f'\x1b]0;{sanitize_osc_text(text, limit=120)}\x07'


def osc_progress(state: ProgressState, value: int | None = None, *, env: Mapping[str, str] | None = None) -> str:
    """Format an OSC 9;4 progress report, sending both passthrough and raw forms inside tmux."""
    if value is None:
        sequence = f'\x1b]9;4;{int(state)}\x07'
    else:
        clamped = max(0, min(100, value))
        sequence = f'\x1b]9;4;{int(state)};{clamped}\x07'
    environ = os.environ if env is None else env
    # Passthrough reaches the outer terminal under `allow-passthrough on`; tmux 3.7+ forwards the raw sequence itself.
    return tmux_passthrough(sequence) + sequence if environ.get('TMUX') else sequence


def _parse_version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in _DIGITS.findall(text)[:3])


def _parse_int(text: str | None) -> int:
    return int(text) if text and text.isdigit() else 0


def _is_known_progress_terminal(name: str, version: str) -> bool:
    lower = name.lower()
    if lower in _PROGRESS_TERMINALS:
        return True
    # iTerm2 before 3.6.6 shows OSC 9;4 as a notification ("4;3"); never guess when version is absent.
    return lower in _ITERM_NAMES and _parse_version(version) >= _ITERM_MIN_VERSION


def _is_old_iterm(name: str, version: str) -> bool:
    return name.lower() in _ITERM_NAMES and not _is_known_progress_terminal(name, version)


def _has_progress_feature(features: str) -> bool:
    """Whether iTerm2's `TERM_FEATURES` advertises `P` (progress bar)."""
    first = features.split()[0] if features else ''
    return 'P' in _TERM_FEATURE.findall(first)


def supports_osc_progress(env: Mapping[str, str] | None = None) -> bool:
    """Whether the terminal in `env` is known to draw OSC 9;4 progress rather than display it as a notification."""
    environ = os.environ if env is None else env
    if environ.get('TERM') in ('dumb', 'unknown'):
        return False
    term_program = environ.get('TERM_PROGRAM', '')
    term_version = environ.get('TERM_PROGRAM_VERSION', '')
    lc_terminal = environ.get('LC_TERMINAL', '')
    lc_version = environ.get('LC_TERMINAL_VERSION', '')
    # Reject older iTerm2 before positive checks, even if a stale tmux server env names another terminal.
    if _is_old_iterm(term_program, term_version) or _is_old_iterm(lc_terminal, lc_version):
        return False
    if _has_progress_feature(environ.get('TERM_FEATURES', '')):
        return True
    if _is_known_progress_terminal(term_program, term_version) or _is_known_progress_terminal(lc_terminal, lc_version):
        return True
    if environ.get('TERM') == 'xterm-ghostty' or environ.get('GHOSTTY_RESOURCES_DIR'):
        return True
    if environ.get('WEZTERM_EXECUTABLE') or environ.get('WT_SESSION') or environ.get('ConEmuANSI') == 'ON':
        return True
    return _parse_int(environ.get('VTE_VERSION')) >= 7900 or _parse_int(environ.get('KONSOLE_VERSION')) >= 260400

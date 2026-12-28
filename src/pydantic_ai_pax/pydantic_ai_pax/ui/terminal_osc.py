"""Terminal emulator escape sequences: OSC 0 titles, OSC 9 notifications, and OSC 9;4 progress."""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum

from rich.console import Console

_CONTROL = re.compile(r'[\x00-\x1f\x7f-\x9f]')
_DIGITS = re.compile(r'\d+')
_TERM_FEATURE = re.compile(r'[A-Z][a-z0-9]*')
# Kitty is left to explicit `progress='on'`: older versions show notifications or ignore it, and it exports no version.
_PROGRESS_TERMINALS = frozenset({'ghostty', 'wezterm', 'vscode', 'mintty', 'warpterminal'})
_ITERM_NAMES = frozenset({'iterm.app', 'iterm2'})
_ITERM_MIN_VERSION = (3, 6, 6)
_TITLE_STACK_TERMINALS = frozenset({'ghostty', 'wezterm', 'iterm.app', 'iterm2', 'vscode', 'kitty'})

# Title-stack support (XTWINOPS CSI 22;0t / CSI 23;0t):
# - Supported: xterm (XTERM_VERSION), iTerm2, WezTerm, Kitty, Ghostty, VS Code/xterm.js, Windows Terminal, VTE 0.56+.
# - Not supported: Apple Terminal (ignores CSI 22/23t, leaving the OSC 0 title until the shell prompt overwrites it)
#   and tmux (manages its own pane title `#T` rather than pushing/popping the outer terminal's stack).
SAVE_TITLE = '\x1b[22;0t'
"""Push the terminal's current window/tab title onto its title stack."""
RESTORE_TITLE = '\x1b[23;0t'
"""Pop the terminal's previous window/tab title from its title stack."""
_TMUX_PREFIX = '\x1bPtmux;'


@dataclass
class TerminalTitleState:
    """OSC 0 title-stack ownership for one terminal, shared across the live sessions it shows."""

    saved: bool = False
    last: str | None = None


def recolours(control: str) -> bool:
    """Whether a forwarded control may change the terminal's colours; titles, notifications and progress do not."""
    if control.startswith(_TMUX_PREFIX):
        control = control.removeprefix(_TMUX_PREFIX).replace('\x1b\x1b', '\x1b')
    return not control.startswith(('\x1b]0;', '\x1b]1;', '\x1b]2;', '\x1b]9;', SAVE_TITLE, RESTORE_TITLE))


def _scan_osc(data: str, start: int) -> tuple[bool, int] | None:
    """Classify an OSC starting at `start`: `(forward_to_terminal, next_pos)`, or `None` if unfinished."""
    next_esc = data.find('\x1b', start + 2)
    bel = data.find('\x07', start + 2) if next_esc == -1 else data.find('\x07', start + 2, next_esc)
    if bel != -1:
        return (not data.startswith('\x1b]8;', start)), bel + 1
    if next_esc == -1 or next_esc + 1 == len(data):
        return None
    if data[next_esc + 1] == '\\':
        return (not data.startswith('\x1b]8;', start)), next_esc + 2
    return False, next_esc


def _scan_tmux_passthrough(data: str, start: int) -> tuple[bool, int] | None:
    """Classify a DCS starting at `start`: `(forward_to_terminal, next_pos)`, or `None` if unfinished."""
    if not data.startswith(_TMUX_PREFIX, start):
        if len(data) - start < len(_TMUX_PREFIX) and _TMUX_PREFIX.startswith(data[start:]):
            return None
        return False, start + 2
    cursor = start + len(_TMUX_PREFIX)
    while True:
        next_esc = data.find('\x1b', cursor)
        if next_esc == -1 or next_esc + 1 == len(data):
            return None
        nxt = data[next_esc + 1]
        if nxt == '\x1b':
            cursor = next_esc + 2
            continue
        if nxt == '\\':
            return True, next_esc + 2
        return False, next_esc


def _scan_title_csi(data: str, start: int) -> tuple[bool, int] | None:
    """Classify a CSI starting at `start`: forward title-stack CSI, hold prefixes, keep others as content."""
    if data.startswith((SAVE_TITLE, RESTORE_TITLE), start):
        return True, start + len(SAVE_TITLE)
    if len(data) - start < len(SAVE_TITLE):
        tail = data[start:]
        if SAVE_TITLE.startswith(tail) or RESTORE_TITLE.startswith(tail):
            return None
    return False, start + 2


def _scan_escape(data: str, esc: int) -> tuple[bool, int] | None:
    """Classify one escape sequence at `esc`: `(forward_to_terminal, next_pos)`, or `None` if unfinished."""
    if esc + 1 == len(data):
        return None
    nxt = data[esc + 1]
    if nxt == ']':
        return _scan_osc(data, esc)
    if nxt == 'P':
        return _scan_tmux_passthrough(data, esc)
    if nxt == '[':
        return _scan_title_csi(data, esc)
    return False, esc + 2


def scan_terminal_controls(data: str) -> tuple[list[str], str, str]:
    """Split `data` into `(controls, content, unfinished_tail)` in one linear pass.

    Forwards tmux DCS passthrough, non-hyperlink OSC, and title-stack CSI (`SAVE_TITLE`/`RESTORE_TITLE`).
    Holds unfinished trailing controls (including split OSC 8 hyperlinks, which stay in `content` once complete).
    """
    controls: list[str] = []
    content: list[str] = []
    pos = 0
    while (esc := data.find('\x1b', pos)) != -1:
        if esc > pos:
            content.append(data[pos:esc])
        result = _scan_escape(data, esc)
        if result is None:
            return controls, ''.join(content), data[esc:]
        forward, end = result
        (controls if forward else content).append(data[esc:end])
        pos = end
    if pos < len(data):
        content.append(data[pos:])
    return controls, ''.join(content), ''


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
    return _TMUX_PREFIX + sequence.replace('\x1b', '\x1b\x1b') + '\x1b\\'


def osc_notification(text: str, *, env: Mapping[str, str] | None = None) -> str:
    """Format an OSC 9 terminal notification prefixed with `Pax: `, wrapped in tmux passthrough inside tmux."""
    body = sanitize_osc_text(text, limit=200)
    # Always prefixing `Pax: ` identifies Pax in multi-tab terminals and keeps ConEmu numeric subcommands inert.
    sequence = f'\x1b]9;Pax: {body}\x07'
    environ = os.environ if env is None else env
    return tmux_passthrough(sequence) if environ.get('TMUX') else sequence


def osc_title(text: str) -> str:
    """Format an OSC 0 tab/window title, or `''` when `text` sanitizes to empty; sent unwrapped for tmux."""
    clean = sanitize_osc_text(text, limit=120)
    return f'\x1b]0;{clean}\x07' if clean else ''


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


def _parse_int(text: str | None) -> int:
    return int(text) if text and text.isdigit() else 0


def _is_known_progress_terminal(name: str, version: str) -> bool:
    lower = name.lower()
    if lower in _PROGRESS_TERMINALS:
        return True
    # iTerm2 before 3.6.6 shows OSC 9;4 as a notification ("4;3"); never guess when version is absent.
    return lower in _ITERM_NAMES and tuple(int(part) for part in _DIGITS.findall(version)[:3]) >= _ITERM_MIN_VERSION


def _is_old_iterm(name: str, version: str) -> bool:
    return name.lower() in _ITERM_NAMES and not _is_known_progress_terminal(name, version)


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
    first_feature = next(iter(environ.get('TERM_FEATURES', '').split()), '')
    if 'P' in _TERM_FEATURE.findall(first_feature):
        return True
    if _is_known_progress_terminal(term_program, term_version) or _is_known_progress_terminal(lc_terminal, lc_version):
        return True
    if environ.get('TERM') == 'xterm-ghostty' or environ.get('GHOSTTY_RESOURCES_DIR'):
        return True
    if environ.get('WEZTERM_EXECUTABLE') or environ.get('WT_SESSION') or environ.get('ConEmuANSI') == 'ON':
        return True
    return _parse_int(environ.get('VTE_VERSION')) >= 7900 or _parse_int(environ.get('KONSOLE_VERSION')) >= 260400


def supports_osc_title_stack(env: Mapping[str, str] | None = None) -> bool:
    """Whether the terminal in `env` is known to honour `CSI 22;0t`/`23;0t` so OSC 0 titles restore cleanly on exit."""
    environ = os.environ if env is None else env
    if environ.get('TERM') in ('dumb', 'unknown') or environ.get('TMUX'):
        return False
    term_program = environ.get('TERM_PROGRAM', '').lower()
    if term_program == 'apple_terminal':
        return False
    if term_program in _TITLE_STACK_TERMINALS or environ.get('LC_TERMINAL', '').lower() in _TITLE_STACK_TERMINALS:
        return True
    if environ.get('TERM') in ('xterm-ghostty', 'xterm-kitty'):
        return True
    if (
        environ.get('GHOSTTY_RESOURCES_DIR')
        or environ.get('KITTY_WINDOW_ID')
        or environ.get('WEZTERM_EXECUTABLE')
        or environ.get('WT_SESSION')
        or environ.get('XTERM_VERSION')
    ):
        return True
    return _parse_int(environ.get('VTE_VERSION')) >= 5600

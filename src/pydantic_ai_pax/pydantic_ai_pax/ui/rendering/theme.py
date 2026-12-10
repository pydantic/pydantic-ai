"""Pax's brand colours, with fixed shades for light terminals and opt-in Termflow palettes."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from typing import IO, TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from rich.syntax import SyntaxTheme
    from termflow.diff import DiffLine, DiffRenderer, DiffTheme
    from termflow.syntax import Highlighter
    from termflow.themes import TerminalPalette

_ACTIVE: ContextVar[Callable[[], str]] = ContextVar('clai_theme', default=lambda: 'default')
_BRANDED: ContextVar[bool] = ContextVar('clai_branded', default=False)
_LIGHT_BACKGROUND: ContextVar[str | None] = ContextVar('clai_light_background', default=None)
_REPORTED_BACKGROUND: ContextVar[str | None] = ContextVar('clai_reported_background', default=None)
_DIFF_BLOCKS: ContextVar[Callable[[], bool]] = ContextVar('clai_diff_blocks', default=lambda: False)


def names() -> tuple[str, ...]:
    """Use the same theme choices as settings validation."""
    # Imported on use: the splash imports this module before it paints, and importing the `config`
    # package builds Pydantic models, whose first build loads every installed Pydantic plugin.
    from pydantic_ai_pax.config.theme_names import names as theme_names

    return theme_names()


def name() -> str:
    """The session's theme name, read at render time so a change applies to the next frame."""
    return _ACTIVE.get()()


@contextmanager
def branded() -> Generator[None]:
    """Mark output in Pydantic's brand colours, which keeps them when a theme change repaints the transcript."""
    token = _BRANDED.set(True)
    try:
        yield
    finally:
        _BRANDED.reset(token)


def painted_in() -> str | None:
    """The theme output written now is painted in, or `None` for branding that no theme recolours."""
    return None if _BRANDED.get() else name()


def current() -> TerminalPalette | None:
    """Read the session's palette; `None` keeps the existing Pax appearance."""
    name = _ACTIVE.get()()
    if name == 'default':
        return None
    from termflow.themes import PALETTES

    return PALETTES[name]


def light_background() -> str | None:
    """The terminal's background when it is light, else `None`; the default theme paints for it."""
    return _LIGHT_BACKGROUND.get()


def reported_background() -> str | None:
    """The background the terminal itself reported (OSC 11), light or dark; a guess does not count."""
    return _REPORTED_BACKGROUND.get()


def color(role: str) -> str:
    """Resolve a brand colour against the selected palette, or the light terminal background, at render time."""
    palette = current()
    shade = role.removeprefix('bold ')
    if palette is not None and shade in _SLOTS:
        resolved = _readable(palette.ansi[_SLOTS[shade]], palette.bg, palette.fg)
    elif light_background() is not None and shade in _ON_LIGHT:  # Only with no palette: each is in `_SLOTS`.
        resolved = _ON_LIGHT[shade][0]
    else:
        return role
    return ('bold ' if role.startswith('bold ') else '') + resolved


_MIN_CONTRAST = 4.5
"""WCAG AA's contrast for text, which palette colours are raised to, short of the palette's own text."""


@cache
def _readable(colour: str, bg: str, fg: str) -> str:
    """`colour` moved towards black or white, keeping its hue, until it reads on `bg` as well as `fg` does."""
    from termflow.themes.palette import blend_hex

    floor = min(_MIN_CONTRAST, _contrast(fg, bg))
    end = max('#000000', '#FFFFFF', key=lambda extreme: _contrast(extreme, bg))
    return next(blended for step in range(21) if _contrast(blended := blend_hex(colour, end, step / 20), bg) >= floor)


def _luminance(colour: str) -> float:
    """WCAG relative luminance."""
    channels = (int(colour[index : index + 2], 16) / 255 for index in (1, 3, 5))
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(a: str, b: str) -> float:
    darker, lighter = sorted((_luminance(a), _luminance(b)))
    return (lighter + 0.05) / (darker + 0.05)


def _lightness(colour: str) -> float:
    """CIELAB L*, which red-green and blue-yellow colour blindness leave nearly unchanged."""
    luminance = _luminance(colour)
    return 116 * luminance ** (1 / 3) - 16 if luminance > 216 / 24389 else luminance * 24389 / 27


def syntax_theme() -> SyntaxTheme:
    """Use native ANSI syntax colours, resolving selected palettes for previews too."""
    from rich.style import Style
    from rich.syntax import ANSI_LIGHT, ANSISyntaxTheme

    palette = current()
    styles = ANSI_LIGHT.copy()
    if palette is not None:
        for token, style in styles.items():
            color = style.color
            if color is not None:
                assert color.number is not None
                styles[token] = style + Style(color=_readable(palette.ansi[color.number], palette.bg, palette.fg))
    return ANSISyntaxTheme(styles)


_DIFF_TINT = 0.28
"""How far a palette's diff backgrounds move from its background towards its green and red, on average."""
_DIFF_SPLITS = (0.08, -0.08, 0.16, -0.16)
"""How much more the addition is tinted than the deletion is, tried in order until their lightness differs."""
_DIFF_LIGHTNESS = 12
"""The L* by which addition and deletion lines differ, so they stay apart without telling red from green."""


def diff_theme() -> DiffTheme:
    """Diff line colours: Pax's own by default, else the palette's green and red over its background."""
    from termflow.diff import DiffTheme
    from termflow.themes.palette import blend_hex

    palette = current()
    if palette is None and light_background() is not None:
        return DiffTheme(addition=DIFF_ADDITION_ON_LIGHT, deletion=DIFF_DELETION_ON_LIGHT, marker_brighten=-0.5)
    if palette is None:
        return DiffTheme(addition=DIFF_ADDITION, deletion=DIFF_DELETION, marker_brighten=2.0)
    pairs = [
        (
            blend_hex(palette.bg, palette.ansi[2], _DIFF_TINT + split),
            blend_hex(palette.bg, palette.ansi[1], _DIFF_TINT - split),
        )
        for split in _DIFF_SPLITS
    ]
    addition, deletion = next(
        (pair for pair in pairs if abs(_lightness(pair[0]) - _lightness(pair[1])) >= _DIFF_LIGHTNESS), pairs[-1]
    )
    return DiffTheme(
        addition=addition,
        deletion=deletion,
        # Markers stand out from their line: brighter on a dark background, darker on a light one.
        marker_brighten=-0.5 if _is_light(palette) else 2.0,
    )


def diff_renderer(*, width: int | None = None) -> DiffRenderer:
    """Render diffs in `diff_theme()` colours, with code that stays readable on light palettes.

    With `display.diff_blocks` on and a `width`, added and removed lines fill their rows in their colour.
    """
    from termflow.diff import DiffRenderer
    from termflow.syntax import Highlighter

    palette = current()
    # Monokai's near-white text vanishes on a light line; `default` leaves names in the palette's foreground.
    highlighter = Highlighter(style='default') if palette is not None and _is_light(palette) else None
    if palette is None and light_background() is not None:
        # `default`'s purple and teal fall under 4.5:1 on the pale red line; `xcode`'s colours all stay above it.
        highlighter = Highlighter(style='xcode')
    if width is not None and _DIFF_BLOCKS.get()():
        return _block_diff_renderer(width=width, highlighter=highlighter, theme=diff_theme())
    return DiffRenderer(highlighter=highlighter, theme=diff_theme())


class _BlockDiffRendererClass(Protocol):
    def __call__(self, *, width: int, highlighter: Highlighter | None, theme: DiffTheme) -> DiffRenderer: ...


def _block_diff_renderer(*, width: int, highlighter: Highlighter | None, theme: DiffTheme) -> DiffRenderer:
    return _block_diff_renderer_class()(width=width, highlighter=highlighter, theme=theme)


@cache
def _block_diff_renderer_class() -> _BlockDiffRendererClass:
    from termflow.ansi.codes import RESET
    from termflow.ansi.color import bg_color
    from termflow.ansi.utils import visible_length
    from termflow.diff import DiffRenderer

    class BlockDiffRenderer(DiffRenderer):
        """Pads added and removed lines in their colour to the end of their last `width`-wide row."""

        def __init__(self, *, width: int, highlighter: Highlighter | None, theme: DiffTheme) -> None:
            super().__init__(highlighter=highlighter, theme=theme)
            self.width = max(1, width)

        def render_line(self, line: DiffLine, language: str = 'text') -> str | None:
            rendered = super().render_line(line, language)
            if not rendered or line.kind not in ('add', 'remove'):
                return rendered
            fill = self.theme.addition if line.kind == 'add' else self.theme.deletion
            return f'{rendered}{bg_color(fill)}{" " * (-visible_length(rendered) % self.width)}{RESET}'

    return BlockDiffRenderer


def prompt_background() -> str | None:
    """The background of the user's own messages: the background moved towards the text colour.

    That is the palette's; under the default theme, the terminal's reported one, towards black or white.
    `None` under the default theme without such a report (the prompts keep their bold text alone, as a
    `COLORFGBG` guess could tint them out of sight) and without `truecolor()`, the signal `sgr()` uses:
    rounded to 256 colours, the tint is often not grey.
    """
    from termflow.themes.palette import blend_hex

    palette = current()
    if palette is not None:
        background, text = palette.bg, palette.fg
    elif (background := reported_background()) is not None:
        text = '#000000' if _is_light_colour(background) else '#FFFFFF'
    else:
        return None
    if not truecolor():
        return None
    # A darker tint stands out more than a lighter one, so a light background moves less.
    return blend_hex(background, text, 0.04 if _is_light_colour(background) else 0.12)


def _is_light(palette: TerminalPalette) -> bool:
    return _is_light_colour(palette.bg)


def _is_light_colour(colour: str) -> bool:
    red, green, blue = (int(colour[index : index + 2], 16) for index in (1, 3, 5))
    return 0.299 * red + 0.587 * green + 0.114 * blue > 128


def roles(name: str) -> tuple[tuple[str, str], ...]:
    """The Rich colour `name` paints each role with; where roles share a colour, the earlier one claims it.

    Roles are the background and foreground, the user's messages' background, diff lines and markers,
    Pax's brand colours, and the 16 ANSI slots. The default theme leaves the background, foreground,
    and slots to the terminal, and tints the message background only from a reported terminal background.
    Output painted in one theme repaints in another by translating its colours role by role.
    """
    with use(lambda: name):
        palette = current()
        diff = diff_theme()
        brands = tuple((f'brand {brand}', color(brand)) for brand in _SLOTS)
        prompt = prompt_background() or 'default'
    surface = (palette.bg, palette.fg) if palette is not None else ('default', 'default')
    return (
        ('background', surface[0]),
        ('foreground', surface[1]),
        ('prompt background', prompt),
        ('diff addition', diff.addition),
        ('diff deletion', diff.deletion),
        ('diff addition marker', diff.addition_marker),
        ('diff deletion marker', diff.deletion_marker),
        *brands,
        *((f'ansi {slot}', palette.ansi[slot] if palette is not None else f'color({slot})') for slot in range(16)),
    )


def apply(name: str, *, output: IO[str]) -> None:
    """Apply a validated choice, or restore terminal defaults after a palette."""
    from termflow.themes import (
        PALETTES,
        apply_palette,  # pyright: ignore[reportUnknownVariableType] -- upstream also accepts an untyped dict.
        reset_palette,
    )

    if name == 'default':
        reset_palette(output=output)
    else:
        apply_palette(PALETTES[name], output=output, register_reset=False)


@contextmanager
def use(
    get_name: Callable[[], str],
    *,
    output: IO[str] | None = None,
    background: str | None = None,
    reported: bool = False,
    diff_blocks: Callable[[], bool] | None = None,
) -> Generator[None]:
    """Scope colours to a shell, leaving the terminal untouched when no palette is chosen.

    `background` is the terminal's background colour (`#RRGGBB`); `None` keeps the enclosing scope's. On a
    light one the default theme paints brand roles in `_ON_LIGHT` and diffs on pale lines; on a dark one
    it keeps its original colours. `reported` says the terminal itself gave `background`, which then also
    tints the default theme's prompts; a guess from `COLORFGBG` does not. `diff_blocks` reads
    `display.diff_blocks` for `diff_renderer()`; `None` keeps the enclosing scope's.
    """
    active = _ACTIVE
    token = active.set(get_name)
    light = _LIGHT_BACKGROUND.set(background if _is_light_colour(background) else None) if background else None
    shown = _REPORTED_BACKGROUND.set(background if reported else None) if background else None
    blocks = _DIFF_BLOCKS.set(diff_blocks) if diff_blocks is not None else None
    try:
        if output is not None and get_name() != 'default':
            apply(get_name(), output=output)
        yield
    finally:
        if output is not None and get_name() != 'default':
            apply('default', output=output)
        if blocks is not None:
            _DIFF_BLOCKS.reset(blocks)
        if shown is not None:
            _REPORTED_BACKGROUND.reset(shown)
        if light is not None:
            _LIGHT_BACKGROUND.reset(light)
        active.reset(token)


LITHIUM = '#E520E9'
CALCIUM = '#FF6550'
PURPLE = '#9B77FF'
AQUA = '#77FFD8'
SUGAR = '#FBFFEA'
LIGHT_PURPLE = '#F0E0FD'
DARK_PURPLE = '#36182D'
ELEMENT_PURPLE = '#49353F'
GREY = '#8F888E'
AI_CYAN = '#00FFEB'
AI_YELLOW = '#D0FF71'

ACCENT = f'bold {LITHIUM}'
INFO = AI_CYAN
SUCCESS = AQUA
WARNING = AI_YELLOW
ERROR = CALCIUM
MUTED = GREY
THINKING = PURPLE
# The logo keeps Pydantic's brand colours under every palette; do not pass these through `color()`.
LOGO = f'bold {LITHIUM}'
BANNER = (LITHIUM, PURPLE, AI_CYAN)
# Dark-theme diff backgrounds: a green and a red at the same depth, so additions read as additions.
DIFF_ADDITION = '#225C2B'
DIFF_DELETION = '#7A2936'
# The same on a light terminal: pale enough that every `xcode` code colour reads on them at 4.5:1.
DIFF_ADDITION_ON_LIGHT = '#E6FFEC'
DIFF_DELETION_ON_LIGHT = '#FFEBE9'

# `roles` gives a shared slot to the first brand here: muted grey text is commoner than element purple.
_SLOTS = {
    LITHIUM: 12,
    CALCIUM: 1,
    PURPLE: 5,
    AQUA: 14,
    SUGAR: 7,
    LIGHT_PURPLE: 15,
    DARK_PURPLE: 0,
    GREY: 8,
    ELEMENT_PURPLE: 8,
    AI_CYAN: 6,
    AI_YELLOW: 3,
}
# The default theme's roles on a light terminal: an xterm 256-colour shade close to each brand colour's hue that
# reads at WCAG AA (4.5:1) on white, cream and light grey, so 256-colour terminals show the same shade;
# `test_theme_preview.py` checks it.
_ON_LIGHT = {
    LITHIUM: ('#AF00AF', 127),
    PURPLE: ('#5F5FAF', 61),
    CALCIUM: ('#AF0000', 124),
    AQUA: ('#005F00', 22),
    GREY: ('#6C6C6C', 242),
    AI_CYAN: ('#005F5F', 23),
    AI_YELLOW: ('#875F00', 94),
    SUGAR: ('#1C1C1C', 234),  # Near-white body text, such as `/plugins` descriptions, becomes near-black.
}
_BASIC = {
    LITHIUM: 95,
    CALCIUM: 91,
    PURPLE: 35,
    AQUA: 96,
    SUGAR: 97,
    LIGHT_PURPLE: 97,
    GREY: 90,
    AI_CYAN: 96,
    AI_YELLOW: 93,
}


def truecolor() -> bool:
    """Whether the terminal advertises 24-bit colour."""
    return os.getenv('COLORTERM', '').lower() in ('truecolor', '24bit')


def sgr(role: str, *, bold: bool = False) -> str:
    """Raw escape for surfaces that bypass Rich, with a 16-colour fallback (on a light terminal, `_ON_LIGHT`'s 256-colour shade)."""
    resolved = color(role)
    if resolved.startswith('bold '):
        resolved = resolved.removeprefix('bold ')
        bold = True
    prefix = '1;' if bold else ''
    if truecolor():
        red, green, blue = (int(resolved[index : index + 2], 16) for index in (1, 3, 5))
        return f'\x1b[{prefix}38;2;{red};{green};{blue}m'
    shade = role.removeprefix('bold ')
    if current() is not None and shade in _SLOTS:
        slot = _SLOTS[shade]
        code = str(30 + slot if slot < 8 else 90 + slot - 8)
    elif light_background() is not None and shade in _ON_LIGHT:
        code = f'38;5;{_ON_LIGHT[shade][1]}'
    else:
        code = str(_BASIC[resolved])
    return f'\x1b[{prefix}{code}m'

"""The alternate-screen loop and pane layout shared by Pax's full-screen menus."""

from collections.abc import Callable
from typing import TextIO, TypeVar

KeyT = TypeVar('KeyT')
ResultT = TypeVar('ResultT')


def heading(text: str, *, focused: bool) -> str:
    """A pane heading in the terminal's own foreground, bold while the pane has focus; `text` must be terminal-safe."""
    return f'\x1b[1m{text}\x1b[0m' if focused else text


def pane_width(terminal_width: int, list_width: int | None = None) -> int:
    """The width of the preview pane termflow lays out beside a list `list_width` cells wide, or of its default width.

    At least 20 cells beside a list of a given width; beside the default list, as termflow lays it out, at least 1.

    The default mirrors `Menu._frame` and `layout.two_columns` in termflow-md 1.0.0, which pass the preview no
    width; `test_wait_folds_urls_to_the_pane_termflow_draws` paints a real frame to catch a change.
    """
    columns = max(10, terminal_width - 1)
    if list_width is None:
        return max(1, columns - max(20, columns // 2) - 3)
    return max(20, columns - list_width - 3)


def run_frame_loop(
    *,
    output: TextIO,
    size: Callable[[], tuple[int, int]],
    frame: Callable[[int, int], list[str]],
    key_source: Callable[[], KeyT],
    handle_key: Callable[[KeyT], ResultT | None],
    failed: Callable[[Exception], None],
    idle: Callable[[], bool] = lambda: False,
) -> ResultT:
    """Paint `frame(width, height)` over the alternate screen until `handle_key` returns a result.

    Repaints after a key, a resize, or an `idle` call, made when no key arrived, that returns `True`.
    An error goes to `failed`, which keeps it inside the alternate screen, and repaints.
    """
    dirty = True
    previous: tuple[int, int] | None = None
    while True:
        current = size()
        if dirty or current != previous:
            lines = frame(*current)
            output.write('\x1b[H' + '\r\n'.join(f'{line}\x1b[K' for line in lines) + '\x1b[J')
            output.flush()
            previous, dirty = current, False
        try:
            key = key_source()
            if key:
                dirty = True
                if (result := handle_key(key)) is not None:
                    return result
            else:
                # Only while no key arrives: a held arrow key must never wait on `idle`.
                dirty = idle()
        except Exception as exc:  # noqa: BLE001 -- errors stay inside the alternate screen.
            failed(exc)
            dirty = True

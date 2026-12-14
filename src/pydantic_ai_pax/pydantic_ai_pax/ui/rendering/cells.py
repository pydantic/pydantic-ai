"""Folding text at a terminal cell width, the way termflow measures it."""

from termflow.ansi.utils import visible_length


def cell_breaks(text: str, width: int) -> list[int]:
    """Where each row after the first starts in `text` folded at `width` cells; a wide character never straddles two."""
    breaks: list[int] = []
    cells = 0
    for index, char in enumerate(text):
        size = visible_length(char)
        if cells and cells + size > width:
            breaks.append(index)
            cells = 0
        cells += size
    return breaks

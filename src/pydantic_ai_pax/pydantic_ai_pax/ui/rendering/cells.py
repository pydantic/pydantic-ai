"""Folding text at a terminal cell width, the way termflow measures it."""

from termflow.ansi.utils import visible_length
from wcwidth import iter_graphemes


def cell_breaks(text: str, width: int) -> list[int]:
    """Where each row after the first starts in `text` folded at `width` cells; a grapheme cluster never straddles two."""
    breaks: list[int] = []
    cells = index = 0
    for cluster in iter_graphemes(text):
        size = visible_length(cluster)
        if cells and cells + size > width:
            breaks.append(index)
            cells = 0
        cells += size
        index += len(cluster)
    return breaks

"""Slash-to-search over termflow menus.

Unit tests, not VCR tests: they drive a local termflow menu with scripted keys and make no model or provider request.
"""

from io import StringIO

import pytest
from termflow.tui import MenuBuilder, MenuItem
from termflow.tui.keys import Key
from termflow.tui.menu import Menu

from pydantic_ai_pax.ui.menus.slash_search import KeyHandler, slash_search


def _ignore(menu: Menu, item: MenuItem) -> None:
    return None


@pytest.mark.parametrize('hotkeys', [{}, {'x': _ignore}])
def test_clearing_a_search_skips_a_disabled_first_row(hotkeys: dict[str, KeyHandler]) -> None:
    keys = iter(['/', 'b', Key.ESCAPE, 'x', Key.ENTER])
    builder = MenuBuilder('Pick').items([MenuItem('Heading', disabled=True), MenuItem('a'), MenuItem('b')])
    menu = slash_search(
        builder.output(StringIO()).size(lambda: (80, 24)),
        footer='Enter select',
        key_source=keys.__next__,
        hotkeys=hotkeys,
    )
    result = menu.run()
    assert result.item is not None and result.item.label == 'a'

"""Keyboard hints describe the controls that the active UI actually dispatches."""

import pytest
from inline_snapshot import snapshot
from termflow.ansi.utils import visible_length

from pydantic_ai_pax.config.input_bindings import KEYBOARD_LABELS, KeyboardLabels
from pydantic_ai_pax.ui.control_hints import CONTROLS, ControlHints, fit_hints, scrolled_hint


def test_scroll_hints_fit_whole_controls() -> None:
    hints: dict[tuple[KeyboardLabels, int], str] = {
        (keyboard, width): scrolled_hint(width=width, keyboard=keyboard)
        for keyboard in KEYBOARD_LABELS
        for width in [0, 1, 2, 3, 8, 17, 18, 20, 30, 80]
    }
    assert hints == snapshot(
        {
            ('neutral', 0): '',
            ('neutral', 1): '',
            ('neutral', 2): '',
            ('neutral', 3): ' ↓ ',
            ('neutral', 8): ' ↓ ',
            ('neutral', 17): ' ↓ PgDn/Fn+↓ ',
            ('neutral', 18): ' ↓ PgDn/Fn+↓ ',
            ('neutral', 20): ' ↓ PgDn/Fn+↓ ',
            ('neutral', 30): ' ↓ PgDn/Fn+↓ page down ',
            ('neutral', 80): ' ↓ more below · PgDn/Fn+↓ page down ',
            ('mac', 0): '',
            ('mac', 1): '',
            ('mac', 2): '',
            ('mac', 3): ' ↓ ',
            ('mac', 8): ' ↓ Fn+↓ ',
            ('mac', 17): ' ↓ Fn+↓ ',
            ('mac', 18): ' ↓ Fn+↓ page down ',
            ('mac', 20): ' ↓ Fn+↓ page down ',
            ('mac', 30): ' ↓ Fn+↓ page down ',
            ('mac', 80): ' ↓ more below · Fn+↓ page down ',
            ('pc', 0): '',
            ('pc', 1): '',
            ('pc', 2): '',
            ('pc', 3): ' ↓ ',
            ('pc', 8): ' ↓ PgDn ',
            ('pc', 17): ' ↓ PgDn ',
            ('pc', 18): ' ↓ PgDn page down ',
            ('pc', 20): ' ↓ PgDn page down ',
            ('pc', 30): ' ↓ PgDn page down ',
            ('pc', 80): ' ↓ more below · PgDn page down ',
        }
    )
    for (_, width), hint in hints.items():
        assert visible_length(hint) <= width


def test_fitting_measures_visible_columns_and_keeps_key_and_action_together() -> None:
    assert fit_hints(['界 scroll', 'Esc close'], width=9) == '界 scroll'
    assert fit_hints(['\x1b[31mEsc close\x1b[0m', 'q close'], width=9) == '\x1b[31mEsc close\x1b[0m'
    assert fit_hints(['Fn+↓ page down'], width=12) == ''
    assert ControlHints(context='text', keyboard='mac').footer(('save', 'cancel'), width=11) == 'Return save'
    with pytest.raises(ValueError, match='has no binding'):
        ControlHints(context='text').hint('page-down')
    for control in CONTROLS:
        for context in control.contexts:
            resolved = ControlHints(context=context).hint(control.action)
            assert resolved.keys == control.keys

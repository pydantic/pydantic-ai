"""Keyboard hints describe the controls that the active UI actually dispatches."""

import pytest
from termflow.ansi.utils import visible_length

from pydantic_ai_pax.config.input_bindings import KEYBOARD_LABELS, KeyboardLabels
from pydantic_ai_pax.ui.control_hints import CONTROLS, ControlHints, fit_hints, scrolled_hint


@pytest.mark.parametrize('keyboard', KEYBOARD_LABELS)
@pytest.mark.parametrize('width', [0, 1, 2, 3, 8, 17, 18, 20, 30, 80])
def test_scroll_hints_fit_whole_controls(keyboard: KeyboardLabels, width: int) -> None:
    hint = scrolled_hint(width=width, keyboard=keyboard)
    assert visible_length(hint) <= width
    if 'Fn' in hint:
        assert 'Fn+↓' in hint
    if 'Pg' in hint:
        assert 'PgDn' in hint
    assert 'latest' not in hint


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

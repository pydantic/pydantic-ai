"""The private keyed-state engine that loaded and lowered instructions are folded, recorded and rendered with."""

from __future__ import annotations as _annotations

from collections.abc import Callable

from pydantic_ai import _state
from pydantic_ai.messages import InstructionDeltaPart, ModelRequest, UserPromptPart


def test_text_hash_is_sha256_hex():
    assert _state.text_hash('a') == 'ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb'


def test_statement_hash_is_lazy_and_absent_for_a_withdrawal():
    assert _state.Statement('a', 'operator').hash == _state.text_hash('a')
    assert _state.Statement(None, 'operator').hash is None


def test_fold_applies_in_order_and_returns_the_replaced_statement():
    fold = _state.KeyedValues[str]()
    assert fold.apply('a', 'one', 'operator') is None
    fold.apply('b', 'two', 'user')
    assert fold.apply('a', 'three', 'none') == _state.Statement('one', 'operator')
    # A restated key keeps its place.
    assert list(fold.statements) == ['a', 'b']
    assert fold.text('a') == 'three'
    assert fold.text('missing') is None
    assert fold.live() == {'a': ('three', 'none'), 'b': ('two', 'user')}


def test_fold_withdrawal_is_kept_but_not_live_and_forget_moves_a_key_to_the_end():
    fold = _state.KeyedValues[str]()
    fold.apply('a', 'one', 'operator')
    fold.apply('b', 'two', 'operator')
    fold.apply('a', None, 'operator')
    assert fold.text('a') is None
    assert list(fold.statements) == ['a', 'b']
    assert fold.live() == {'b': ('two', 'operator')}

    assert fold.forget('a') == _state.Statement(None, 'operator')
    assert fold.forget('a') is None
    fold.apply('a', 'again', 'operator')
    assert list(fold.statements) == ['b', 'a']


def test_differs():
    stated = _state.Statement('one', 'operator')
    assert _state.differs(None, 'one', 'operator')
    assert not _state.differs(None, None, 'operator')
    assert not _state.differs(stated, 'one', 'operator')
    assert _state.differs(stated, 'two', 'operator')
    assert _state.differs(stated, None, 'operator')
    # Only the authority changed: the text is stated again.
    assert _state.differs(stated, 'one', 'user')
    # A withdrawal has no authority to change.
    withdrawn = _state.Statement(None, 'operator')
    assert not _state.differs(withdrawn, None, 'none')


def test_record_on_appends_to_every_target_and_skips_no_changes():
    targets = [ModelRequest(parts=[UserPromptPart(content='a')]), ModelRequest(parts=[UserPromptPart(content='b')])]
    change = InstructionDeltaPart(id=None, content='x')
    _state.record_on(targets, [])
    assert [len(target.parts) for target in targets] == [1, 1]
    _state.record_on(targets, [change])
    assert [target.parts[-1] for target in targets] == [change, change]


def test_render_change():
    def diff(previous: str) -> str:
        return f'diff from {previous}'

    base = _state.text_hash('base')
    # Matching base and a shorter diff.
    assert render('x' * 40, 'base', base, diff) == 'diff from base'
    # The diff isn't shorter.
    assert render('short', 'base', base, diff) == 'short'
    # A base the model doesn't have, no base, or no hash recorded: the full value.
    assert render('x' * 40, 'other', base, diff) == 'x' * 40
    assert render('x' * 40, None, base, diff) == 'x' * 40
    assert render('x' * 40, 'base', None, diff) == 'x' * 40


def render(full: str, previous: str | None, base_hash: str | None, diff: Callable[[str], str]) -> str:
    return _state.render_change(full=full, previous=previous, base_hash=base_hash, diff=diff)

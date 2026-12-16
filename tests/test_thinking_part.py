from __future__ import annotations as _annotations

import pytest

from pydantic_ai import ModelResponsePart, TextPart, ThinkingPart, ThinkingPartDelta
from pydantic_ai._thinking_part import split_content_into_text_and_thinking

from ._inline_snapshot import snapshot


@pytest.mark.parametrize(
    'thinking_tags, content, parts',
    [
        # default <think>…</think> cases
        (
            ('<think>', '</think>'),
            'foo bar',
            [TextPart(content='foo bar')],
        ),
        (
            ('<think>', '</think>'),
            'foo bar<think>thinking</think>',
            [TextPart(content='foo bar'), ThinkingPart(content='thinking')],
        ),
        (
            ('<think>', '</think>'),
            'foo bar<think>thinking</think>baz',
            [
                TextPart(content='foo bar'),
                ThinkingPart(content='thinking'),
                TextPart(content='baz'),
            ],
        ),
        (
            ('<think>', '</think>'),
            'foo bar<think>thinking',
            [TextPart(content='foo bar'), TextPart(content='thinking')],
        ),
        (
            ('<think>', '</think>'),
            'foo bar<custom>thinking</custom>baz',
            [TextPart(content='foo bar<custom>thinking</custom>baz')],
        ),
        (
            ('<think>', '</think>'),
            '<think>a</think><think></think>b<think>c</think>',
            [ThinkingPart(content='a'), ThinkingPart(content=''), TextPart(content='b'), ThinkingPart(content='c')],
        ),
        (
            ('<think>', '</think>'),
            'foo<think>',
            [TextPart(content='foo')],
        ),
        (
            ('<think>', '</think>'),
            '<think>',
            [],
        ),
        (
            ('<think>', '</think>'),
            'a <thin<think>b</think> c</thin',
            [TextPart(content='a <thin'), ThinkingPart(content='b'), TextPart(content=' c</thin')],
        ),
        (
            ('<think>', '</think>'),
            'hello <thi',
            [TextPart(content='hello <thi')],
        ),
        # custom <custom>…</custom> cases
        (
            ('<custom>', '</custom>'),
            'foo bar',
            [TextPart(content='foo bar')],
        ),
        (
            ('<custom>', '</custom>'),
            'foo bar<custom>thinking</custom>',
            [TextPart(content='foo bar'), ThinkingPart(content='thinking')],
        ),
        (
            ('<custom>', '</custom>'),
            'foo bar<custom>thinking</custom>baz',
            [
                TextPart(content='foo bar'),
                ThinkingPart(content='thinking'),
                TextPart(content='baz'),
            ],
        ),
        (
            ('<custom>', '</custom>'),
            'foo bar<custom>thinking',
            [TextPart(content='foo bar'), TextPart(content='thinking')],
        ),
        (
            ('<custom>', '</custom>'),
            'foo bar<think>thinking</think>baz',
            [TextPart(content='foo bar<think>thinking</think>baz')],
        ),
        # empty start tag cases
        (
            ('', '</think>'),
            'thinking</think>after',
            [ThinkingPart(content='thinking'), TextPart(content='after')],
        ),
        (
            ('', '</think>'),
            'thinking</think>',
            [ThinkingPart(content='thinking')],
        ),
        (
            ('', '</think>'),
            '</think>after',
            [ThinkingPart(content=''), TextPart(content='after')],
        ),
        (
            ('', '</think>'),
            '  \nthinking</think>after',
            [ThinkingPart(content='  \nthinking'), TextPart(content='after')],
        ),
        (
            ('', '</think>'),
            'thinking</think>after</think>more',
            [ThinkingPart(content='thinking'), TextPart(content='after</think>more')],
        ),
        # In non-streaming, an unclosed tag becomes TextPart (consistent with unclosed `<think>` above and #4741),
        # whereas streaming keeps an already-started ThinkingPart when `</think>` never arrives.
        (
            ('', '</think>'),
            'text only',
            [TextPart(content='text only')],
        ),
        (
            ('', '</think>'),
            '',
            [],
        ),
        (
            None,
            '<think>x</think>answer',
            [TextPart(content='<think>x</think>answer')],
        ),
        (
            None,
            '',
            [],
        ),
    ],
)
def test_split_content(thinking_tags: tuple[str, str] | None, content: str, parts: list[ModelResponsePart]):
    assert split_content_into_text_and_thinking(content, thinking_tags) == parts


@pytest.mark.parametrize('thinking_tags', [('', ''), ('<think>', '')])
def test_split_content_rejects_empty_close_tag(thinking_tags: tuple[str, str]):
    with pytest.raises(ValueError, match='`close_tag` must not be empty'):
        split_content_into_text_and_thinking('hello', thinking_tags)


def test_thinking_part_delta_applies_both_content_and_signature():
    thinking_part = ThinkingPart(content='Initial content', signature='initial_sig')
    delta = ThinkingPartDelta(content_delta=' added', signature_delta='new_sig')

    result = delta.apply(thinking_part)

    # The content is appended, and the signature is updated.
    assert result == snapshot(ThinkingPart(content='Initial content added', signature='new_sig'))


def test_thinking_part_delta_applies_signature_only():
    thinking_part = ThinkingPart(content='Initial content', signature='initial_sig')
    delta_sig_only = ThinkingPartDelta(content_delta=None, signature_delta='sig_only')

    result_sig_only = delta_sig_only.apply(thinking_part)

    # The content is unchanged, and the signature is updated.
    assert result_sig_only == snapshot(ThinkingPart(content='Initial content', signature='sig_only'))


def test_thinking_part_delta_applies_content_only_preserves_signature():
    thinking_part = ThinkingPart(content='Initial content', signature='initial_sig')
    delta_content_only = ThinkingPartDelta(content_delta=' more', signature_delta=None)

    result_content_only = delta_content_only.apply(thinking_part)

    # The content is appended, and the signature is preserved.
    assert result_content_only == snapshot(ThinkingPart(content='Initial content more', signature='initial_sig'))


def test_thinking_part_delta_applies_to_part_with_none_signature():
    thinking_part_no_sig = ThinkingPart(content='No sig content', signature=None)
    delta_to_none_sig = ThinkingPartDelta(content_delta=' extra', signature_delta='added_sig')

    result_none_sig = delta_to_none_sig.apply(thinking_part_no_sig)

    # The content is appended, and the signature is updated.
    assert result_none_sig == snapshot(ThinkingPart(content='No sig content extra', signature='added_sig'))


def test_streaming_parts_manager_with_thinking_tags_none():
    from pydantic_ai._parts_manager import ModelResponsePartsManager
    from pydantic_ai.models import ModelRequestParameters

    manager = ModelResponsePartsManager(ModelRequestParameters())
    for chunk in ['<thi', 'nk>x</th', 'ink>ans', 'wer']:
        list(manager.handle_text_delta(vendor_part_id='content', content=chunk, thinking_tags=None))
    list(manager.release_held_text())
    assert manager.get_parts() == [TextPart(content='<think>x</think>answer')]


def test_render_replayed_thinking_with_thinking_tags_none():
    from pydantic_ai._thinking_part import render_replayed_thinking

    text, carry_in_user_turn = render_replayed_thinking('internal', {'thinking_tags': None})
    assert carry_in_user_turn is True
    assert '<assistant_thinking>' in text
    assert 'internal' in text

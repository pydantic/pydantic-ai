from __future__ import annotations

from typing import cast

from anthropic.types.beta import (
    BetaCacheControlEphemeralParam,
    BetaContentBlockParam,
    BetaMessageParam,
    BetaTextBlockParam,
)

from pydantic_ai._framing import system_frame
from pydantic_ai.models.anthropic._message_passes import anchor_system_messages


def _messages_with_system(*content: BetaContentBlockParam, clear_at: bool = False) -> list[BetaMessageParam]:
    system_message: dict[str, object] = {'role': 'system', 'content': list(content)}
    if clear_at:
        system_message['clear_at'] = 'next_user_message'
    return [
        cast('BetaMessageParam', {'role': 'assistant', 'content': [BetaTextBlockParam(text='Done.', type='text')]}),
        cast('BetaMessageParam', system_message),
    ]


def test_anchor_moves_text_to_sealed_user_turn_and_preserves_cache_control() -> None:
    cache_control = BetaCacheControlEphemeralParam(type='ephemeral')
    messages = _messages_with_system(
        BetaTextBlockParam(text='First instruction.', type='text'),
        BetaTextBlockParam(text='Second instruction.', type='text', cache_control=cache_control),
    )
    assistant_message = messages[0]

    anchor_system_messages(messages)

    assert messages == [
        assistant_message,
        {
            'role': 'user',
            'content': [
                BetaTextBlockParam(text=system_frame('First instruction.', sealed=True), type='text'),
                BetaTextBlockParam(
                    text=system_frame('Second instruction.', sealed=True), type='text', cache_control=cache_control
                ),
            ],
        },
    ]


def test_anchor_moves_text_but_keeps_tool_availability_blocks_native() -> None:
    text_block = BetaTextBlockParam(text='Use the new tool.', type='text')
    tool_addition = cast('BetaContentBlockParam', {'type': 'tool_addition', 'tools': []})
    tool_removal = cast('BetaContentBlockParam', {'type': 'tool_removal', 'tool_names': []})
    messages = _messages_with_system(text_block, tool_addition, tool_removal)
    assistant_message = messages[0]

    anchor_system_messages(messages)

    assert messages == [
        assistant_message,
        {
            'role': 'user',
            'content': [BetaTextBlockParam(text=system_frame(text_block['text'], sealed=True), type='text')],
        },
        {'role': 'system', 'content': [tool_addition, tool_removal]},
    ]


def test_anchor_leaves_clear_at_entry_native_and_uses_neutral_marker() -> None:
    text_block = BetaTextBlockParam(text='Retry without output.', type='text')
    messages = _messages_with_system(text_block, clear_at=True)
    assistant_message, system_message = messages

    anchor_system_messages(messages)

    assert messages == [
        assistant_message,
        {'role': 'user', 'content': [BetaTextBlockParam(text='<pyai:continue/>', type='text')]},
        system_message,
    ]


def test_anchor_uses_neutral_marker_for_tool_only_entry() -> None:
    tool_addition = cast('BetaContentBlockParam', {'type': 'tool_addition', 'tools': []})
    messages = _messages_with_system(tool_addition)
    assistant_message, system_message = messages

    anchor_system_messages(messages)

    assert messages == [
        assistant_message,
        {'role': 'user', 'content': [BetaTextBlockParam(text='<pyai:continue/>', type='text')]},
        system_message,
    ]


def test_anchor_does_not_rewrite_text_when_a_user_turn_already_precedes_it() -> None:
    messages = _messages_with_system(BetaTextBlockParam(text='Keep this native.', type='text'))
    messages.insert(
        1, cast('BetaMessageParam', {'role': 'user', 'content': [BetaTextBlockParam(text='Question', type='text')]})
    )
    original_messages = messages.copy()

    anchor_system_messages(messages)

    assert messages == original_messages

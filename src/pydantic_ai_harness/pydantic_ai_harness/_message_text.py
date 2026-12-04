"""Message-text helpers shared by capabilities that read or rewrite history as text.

These return a part's text without its media: a file's `repr` carries its bytes at ~3 characters
per byte, so folding it in would bloat token estimates, prompts, and search indexes alike. The ones
core's token estimate reads are core's.
"""

from __future__ import annotations

from dataclasses import replace

from pydantic_ai._token_estimate import (
    CHARS_PER_TOKEN as CHARS_PER_TOKEN,
    capability_part_text as capability_part_text,
    tool_return_text as _result_text,
    user_prompt_texts as user_prompt_texts,
)
from pydantic_ai.messages import (
    StructuredContent,
    TextContent,
    ToolReturnPart,
    UserPromptPart,
    is_multi_modal_content,
)


def with_text(item: str | TextContent, text: str) -> str | TextContent:
    """`item` with its text replaced by `text`, keeping its shape and any `TextContent.metadata`.

    An item whose text is unchanged is returned as it is. A `StructuredContent` whose text changes
    becomes a plain `TextContent`: a model that takes structured input natively is sent its `value`,
    which keeping the item would let through unredacted or untruncated.
    """
    if isinstance(item, str):
        return text
    if text == item.content:
        return item
    if isinstance(item, StructuredContent):
        return TextContent(text, metadata=item.metadata)
    return replace(item, content=text)


def user_prompt_text(part: UserPromptPart) -> str:
    """The textual items of a user prompt joined with spaces, skipping binary and URL content."""
    return ' '.join(user_prompt_texts(part))


def tool_return_text(part: ToolReturnPart) -> str:
    """The tool return's content as text, then its attachments', with each file named by identifier rather than spelled out.

    The attachments are what the call returned beside its result (`ToolReturn.content`), which the model reads as part
    of the tool result. Core's token estimate counts only the result, so this is separate from it.
    """
    texts = [_result_text(part)]
    for attachment in part.attachments:
        item = attachment.content
        if isinstance(item, str | TextContent):
            texts.append(item if isinstance(item, str) else item.content)
        elif is_multi_modal_content(item):
            texts.append(f'See file {item.identifier}.')
    return ' '.join(texts)

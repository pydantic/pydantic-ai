from __future__ import annotations as _annotations

from pydantic_ai import TextPart, ThinkingPart

from ._framing import ASSISTANT_THINKING_TAG, frame
from ._text_tag_scanner import TagBody, TagEnd, TagSpec, Text, TextTagScanner
from .profiles import DEFAULT_THINKING_TAGS, ModelProfile

REDACTED_THINKING_PART_IDS = frozenset({'redacted_thinking', 'redacted_content'})
"""The `ThinkingPart.id`s of Claude's redacted thinking: `AnthropicModel` records it as `redacted_thinking` and
`BedrockConverseModel` as `redacted_content`, both with the same encrypted data as the `signature`."""


def split_content_into_text_and_thinking(
    content: str, thinking_tags: tuple[str, str] | None
) -> list[ThinkingPart | TextPart]:
    """Split a string into text and thinking parts.

    Some models don't return the thinking part as a separate part, but rather as a tag in the content.
    This function splits the content into text and thinking parts, or keeps it as plain text when
    `thinking_tags` is `None`.
    """
    if thinking_tags is None:
        return [TextPart(content=content)] if content else []
    scanner = TextTagScanner([TagSpec.literal(*thinking_tags)])
    parts: list[ThinkingPart | TextPart] = []
    thinking: list[str] = []
    for segment in [*scanner.feed(content), *scanner.flush()]:
        if isinstance(segment, Text):
            # Text held back at the end of the content comes from `flush`, so it joins the text before it.
            if parts and isinstance(last := parts[-1], TextPart):
                parts[-1] = TextPart(content=last.content + segment.text)
            else:
                parts.append(TextPart(content=segment.text))
        elif isinstance(segment, TagBody):
            thinking.append(segment.text)
        elif isinstance(segment, TagEnd):
            content, thinking = ''.join(thinking), []
            if segment.closed:
                parts.append(ThinkingPart(content=content))
            elif content:
                # A thinking tag that is never closed is lost, and what follows it is text.
                parts.append(TextPart(content=content))
    return parts


def render_replayed_thinking(content: str, profile: ModelProfile) -> tuple[str, bool]:
    """Render reasoning that can't be replayed through a model's native channel, as tagged text.

    The inverse of [`split_content_into_text_and_thinking`][pydantic_ai._thinking_part.split_content_into_text_and_thinking]:
    a `ThinkingPart` that arrived unsigned or from another provider has no native block to ride, so the
    only way to keep it in the history at all is to write it out as text.

    Returns the text and whether it has to go in a *user* message rather than the assistant turn it was
    produced in, which is what
    [`mimics_assistant_message_formatting`][pydantic_ai.profiles.ModelProfile.mimics_assistant_message_formatting]
    decides. Reasoning that stays in its own turn keeps the model's own thinking tags, which is how it
    would have written the reasoning itself. Reasoning carried into a user message can't: attributed to
    the user, it reads as something the user thought, so it gets an `assistant_thinking` wrapper instead.

    The wrapper carries no attributes. Naming the producing model would need `ModelResponse.model_name`,
    which UI adapters deliberately don't send to the client (it can hold an account id or org name, see
    https://github.com/pydantic/pydantic-ai/issues/5174), so a history that went through a UI would render
    differently from the server's copy and miss the prompt cache. And a `provider` attribute on its own makes
    `claude-opus-4-5` copy the wrapper into its answers (8/8 live, against 0/8 bare), which is the leak
    this placement exists to stop. The tag is rendered here, for the model the request goes to, and never
    stored.

    Both answers come from the profile, so the tag names and the meaning of that flag live in one place
    across every adapter that replays reasoning as text; where the carried text ends up is the caller's,
    because only the adapter knows what its wire accepts next to a tool result or a mid-conversation
    instruction.
    """
    tags = profile.get('thinking_tags', DEFAULT_THINKING_TAGS)
    carry_in_user_turn = profile.get('mimics_assistant_message_formatting', False) or tags is None
    if carry_in_user_turn:
        # The reasoning goes in as written. A lookalike in it gets a note in the application's voice
        # (`_note_lookalike_frames`).
        text = frame(ASSISTANT_THINKING_TAG, f'\n{content}\n')
    else:
        assert tags is not None
        start_tag, end_tag = tags
        text = '\n'.join([start_tag, content, end_tag])
    return text, carry_in_user_turn

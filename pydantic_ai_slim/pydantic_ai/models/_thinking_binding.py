"""What `AnthropicModel` and `BedrockConverseModel` share to recover from a replayed thinking block that Claude rejects.

Dependency-free, since `BedrockConverseModel` can't import the `anthropic` package.
"""

from __future__ import annotations as _annotations

from collections.abc import Mapping

THINKING_BINDING_BETA = 'thinking-binding-controls-2026-08-01'

STALE_THINKING_BLOCK_MARKER = 'The block is bound to a different conversation'


def can_add_drop_block(thinking: Mapping[str, object] | None) -> bool:
    """Whether a request may add `drop_block` to its wire `thinking` object, `None` when it sets none.

    Not when the caller set a `block_binding` of their own, and not for a thinking type other than
    `adaptive`, since Anthropic accepts `block_binding` only alongside adaptive thinking. A missing
    type counts as adaptive, which is what `drop_stale_thinking_blocks` fills in.
    """
    return thinking is None or ('block_binding' not in thinking and thinking.get('type', 'adaptive') == 'adaptive')


def drop_stale_thinking_blocks(thinking: Mapping[str, object] | None) -> dict[str, object]:
    """The `thinking` object for the retried request, carrying the caller's own config plus the drop.

    A binding model emits thinking blocks whether or not the request configured thinking, so the
    retry usually has no `thinking` object for the binding to ride in, and one the caller set may
    carry no `type`. Claude Sonnet 5.5 and Haiku 5.5 reject a `thinking` object without a `type`, and every binding
    model thinks adaptively when none is given, so `'adaptive'` fills the gap without changing what
    the caller asked for.
    """
    return {'type': 'adaptive', **(thinking or {}), 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}


class AnthropicStaleThinkingBlockWarning(Warning):
    """Warning raised when Anthropic rejected a replayed thinking block and Pydantic AI retried without it.

    `BedrockConverseModel` raises it too, for the same models on Bedrock, and it is importable from
    `pydantic_ai.models.bedrock` there.

    Claude Fable 5.1 and 5.2, Claude Mythos 5.2, Claude Opus 5.5 and 5.6, Claude Sonnet 5.5 and 5.6, and
    Claude Haiku 5.5 bind each thinking block to the conversation prefix that produced it and reject a replay once
    that prefix changes — which a dynamic [instructions][pydantic_ai.Agent.instructions] function and a
    [filtered toolset](../../toolsets.md#filtering-tools) both do by design. Fable 5.2, Mythos 5.2, Opus 5.6, and
    Sonnet 5.6 enforce the check on every account; the other models enforce it for accounts created on or after
    2026-08-31, and for older accounts record the mismatch and act on it only if the request asks it to.

    Pydantic AI therefore asks for nothing by default, so an older account keeps replaying its
    reasoning untouched. Where the check is enforced, the rejected request is retried once with
    `thinking.block_binding.prefix_mismatch_behavior='drop_block'`: the stale block is dropped, the
    run continues, and later requests carrying that response history keep asking for the drop as
    the provider requires. The drop is recorded on
    [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details] and as
    an `anthropic.input_transformations` span event (`bedrock.input_transformations` on Bedrock).
    """

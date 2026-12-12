"""The warning for a replayed thinking block that a provider rejected and Pydantic AI retried without."""

from __future__ import annotations as _annotations


class AnthropicStaleThinkingBlockWarning(Warning):
    """Warning raised when Anthropic rejected a replayed thinking block and Pydantic AI retried without it.

    `BedrockConverseModel` raises it too, for the same models on Bedrock.

    Claude Fable 5.1 and 5.2, Claude Mythos 5.2, Claude Opus 5.5, Claude Sonnet 5.5, and Claude Haiku 5.5 bind each
    thinking block to the conversation prefix that produced it and reject a replay once that prefix changes — which a
    dynamic [instructions][pydantic_ai.Agent.instructions] function and a
    [filtered toolset](../../toolsets.md#filtering-tools) both do by design. Fable 5.2 and Mythos 5.2 enforce the check
    on every account; the other models enforce it for accounts created on or after 2026-08-31, and for older accounts
    record the mismatch and act on it only if the request asks it to.

    Pydantic AI therefore asks for nothing by default, so an older account keeps replaying its
    reasoning untouched. Where the check is enforced, the rejected request is retried once with
    `thinking.block_binding.prefix_mismatch_behavior='drop_block'`: the stale block is dropped, the
    run continues, and later requests carrying that response history keep asking for the drop as
    Anthropic requires. The drop is recorded on
    [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details] and as
    an `anthropic.input_transformations` span event.
    """

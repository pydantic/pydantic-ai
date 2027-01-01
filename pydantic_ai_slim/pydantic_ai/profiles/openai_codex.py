from __future__ import annotations as _annotations

from . import ModelProfile, merge_profile
from .openai import OpenAIModelProfile, openai_model_profile


def openai_codex_model_profile(model_name: str) -> ModelProfile:
    """Get the model profile for OpenAI Codex subscription-auth models.

    The Codex backend speaks the Responses API with a narrower dialect than the standard OpenAI
    endpoint: it serves streaming responses only, requires `store=false`, rejects sampling/tuning
    request fields (verified live on PR [#6433](https://github.com/pydantic/pydantic-ai/pull/6433)),
    rejects the explicit prompt caching fields, and does not expose server-side input-token counting or the Batch API.
    """
    return merge_profile(
        # This profile doesn't get the `ComputerTool` that `OpenAIProvider` adds: it is unverified on the Codex backend.
        openai_model_profile(model_name),
        OpenAIModelProfile(
            # Drop unsupported generic settings for portability. Forward explicit `openai_*`
            # settings so the API reports incompatibilities instead of silently ignoring them.
            openai_unsupported_model_settings=(
                'max_tokens',
                'temperature',
                'top_p',
            ),
            openai_responses_requires_streaming=True,
            openai_responses_requires_store_false=True,
            openai_supports_input_token_counting=False,
            openai_supports_batch_api=False,
            # Only `POST /v1/responses` is served, and it requires streaming and `store=false`: there's no
            # `/responses/compact` for `NativeCompaction` to call.
            supports_compaction_on_demand=False,
            # The backend rejects `prompt_cache_options` and `prompt_cache_breakpoint` with a 400 on every
            # model it serves, and caches prompts implicitly instead, so the unified `cache` setting has
            # nothing to turn on.
            openai_supports_prompt_cache_breakpoints=False,
            supports_cache=False,
            supported_cache_retentions=(),
            # Not verified against the Codex backend, which rejects fields the standard endpoint accepts.
            openai_responses_supports_prompt_cache_diagnostics=False,
            openai_responses_supports_max_reasoning_effort=False,
            # The Codex backend accepted hosted tool search replayed under `queries` in the
            # `test_codex_deferred_tool_search` recording; `paths` is unverified there, so it does
            # not inherit the OpenAI API's `paths`.
            openai_hosted_tool_search_replay_key='queries',
        ),
    )

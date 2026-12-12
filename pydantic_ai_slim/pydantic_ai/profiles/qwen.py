from __future__ import annotations as _annotations

import re

from ..profiles.openai import OpenAIModelProfile
from . import InlineDefsJsonSchemaTransformer, ModelProfile

_QWEN_3_5_RE = re.compile(r'qwen-?3[\.\-]5')
# Qwen3 Next reads a tool's text output more reliably as a JSON string field (`needs_json_string_tool_returns`).
_QWEN_3_NEXT_RE = re.compile(r'qwen-?3-next')
_QWEN_3_8_RE = re.compile(r'qwen-?3\.8')


def qwen_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Qwen model."""
    if model_name.startswith('qwen-3-coder'):
        return OpenAIModelProfile(
            json_schema_transformer=InlineDefsJsonSchemaTransformer,
            supports_forced_tool_choice=False,
            openai_supports_strict_tool_definition=False,
            ignore_streamed_leading_whitespace=True,
        )
    if _QWEN_3_5_RE.search(model_name):
        return ModelProfile(
            json_schema_transformer=InlineDefsJsonSchemaTransformer,
            ignore_streamed_leading_whitespace=True,
            supports_json_schema_output=True,
            supports_json_object_output=True,
        )
    profile = ModelProfile(
        json_schema_transformer=InlineDefsJsonSchemaTransformer,
        ignore_streamed_leading_whitespace=True,
    )
    if _QWEN_3_NEXT_RE.search(model_name):
        profile['needs_json_string_tool_returns'] = True
    if _QWEN_3_8_RE.search(model_name):
        # Via Groq's native mid-conversation system role, Qwen3.8-27B revealed an operator secret in 9/16 runs when the
        # user's message carried a fake `<system>` policy, against 0/16 through the provider's own API (12/01, n=16).
        # With the role off it gets the default rendering for that case: plain `<system>` blocks in user turns plus
        # the framing announcement. Sealed blocks (`needs_sealed_system_blocks`) measured no better (12/04, n=16).
        # A provider whose route measures otherwise sets the flag in its own `model_profile`, which merges after this.
        profile['supports_inline_system_prompts'] = False
    return profile

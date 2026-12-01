from __future__ import annotations as _annotations

import re

from . import ModelProfile

# Hosts spell DeepSeek V4 point releases differently: `deepseek-v4.1-flash`, `deepseek-v4p1-flash` and
# `deepseek-v4-1-flash` all denote V4.1. Only the `.` and `p` spellings need the optional group: the hyphenated one
# already starts with `deepseek-v4-`. Normalizing version spellings before matching (#12102) would leave only `\.\d+`.
_DEEPSEEK_V4_PATTERN = re.compile(r'deepseek-v4(?:[.p-]\d+)?-')


def deepseek_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a DeepSeek model."""
    is_r1 = model_name == 'r1' or model_name.startswith('deepseek-r1') or model_name == 'deepseek-reasoner'
    # V4 models and their point releases (deepseek-v4-flash, deepseek-v4.1-flash, …) support thinking via reasoning_effort
    # but do not always enable it — thinking_always_enabled stays False.
    is_v4 = _DEEPSEEK_V4_PATTERN.match(model_name) is not None
    # `default_cache_retention` is intentionally left unset (None): DeepSeek's context-caching docs only
    # say unused cache "will be automatically cleared, usually within a few hours to a few days" and
    # commit to no retention floor, so we can't predict a cold cache. https://api-docs.deepseek.com/guides/kv_cache
    return ModelProfile(
        ignore_streamed_leading_whitespace=is_r1,
        supports_thinking=is_r1 or is_v4,
        thinking_always_enabled=is_r1,
        supports_image_input=False,
        supports_document_input=False,
        supports_audio_file_input=False,
        supports_video_input=False,
    )

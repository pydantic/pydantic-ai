"""Profiles for open-weight models under the names a self-hosted server gives them.

A server such as oMLX or Rapid-MLX names a model after its folder, like `Qwen3.8-Flash-Next-oQ4e-mtp`: no `vendor/`
prefix, and a suffix for the quantization. Each entry is limited to the release whose template or encoder was read.

A template that renders a later system message doesn't mean the model follows it, so `supports_inline_system_prompts` is
only on where that was measured: agent runs with a rule that arrives halfway, on oMLX 0.8.9.
"""

from __future__ import annotations as _annotations

import re
from typing import Final

from .openai import OpenAIModelProfile

_OPEN_WEIGHT_PROFILES: Final[tuple[tuple[re.Pattern[str], OpenAIModelProfile], ...]] = (
    (
        # The template raises on a system message that isn't first, on a second leading one, and on content parts
        # other than text, images and video. `enable_thinking=false` turns thinking off; servers map `none` to it.
        # A later system message was followed in 24 of 40 runs when sent natively, which oMLX rewrites as a note in a user
        # message, and in 40 of 40 as a `<system>` block.
        # https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/chat_template.jinja
        re.compile(r'qwen3[.p-]8-flash-next(?:-|$)'),
        OpenAIModelProfile(
            supports_thinking=True,
            thinking_enabled_by_default=True,
            openai_reasoning_efforts=frozenset(('none', 'low', 'medium', 'xhigh')),
            supports_inline_system_prompts=False,
            openai_chat_supports_multiple_system_messages=False,
            openai_chat_supports_document_input=False,
            supports_audio_file_input=False,
        ),
    ),
    (
        # The template renders `system` in place at any position, and accepts the efforts `off`, `low`, `high` and
        # `xhigh`; servers map `none` to `off`. It raises on document parts.
        # A later system message was followed in 32 of 40 runs natively, 35 as a sealed block and 17 as a plain `<system>`
        # block, so the native role stays on, and blocks are sealed where a `profile=` turns it off.
        # https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja
        re.compile(r'qwen4-35b-a3b(?:-|$)'),
        OpenAIModelProfile(
            supports_thinking=True,
            thinking_enabled_by_default=True,
            openai_reasoning_efforts=frozenset(('none', 'low', 'high', 'xhigh')),
            supports_inline_system_prompts=True,
            needs_sealed_system_blocks=True,
            openai_chat_supports_document_input=False,
        ),
    ),
    (
        # The template has no way to turn reasoning off. It leaves out content parts it doesn't know, such as documents
        # and audio, without an error. It renders a later system message in place, but the model followed one in 1 of 32
        # runs on oMLX and 0 of 18 on Rapid-MLX, so this is the model, not the server. As a sealed block it was followed
        # in 31 of 31 and 18 of 18; as a plain `<system>` block in 30 of 32 and 9 of 15.
        # https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja
        re.compile(r'muse-glimmer-1[.p-]5(?:-|$)'),
        OpenAIModelProfile(
            supports_thinking=True,
            thinking_always_enabled=True,
            thinking_enabled_by_default=True,
            openai_reasoning_efforts=frozenset(('low', 'medium', 'high', 'xhigh')),
            supports_inline_system_prompts=False,
            needs_sealed_system_blocks=True,
            openai_chat_supports_document_input=False,
            supports_audio_file_input=False,
        ),
    ),
    (
        # The encoder names no default between its chat and thinking modes, so the server picks it and, unlike on
        # `DeepSeekProvider`, `thinking_enabled_by_default` stays unset.
        # The encoder has the named efforts `low`, `high` and `max`, servers map `none` to its chat mode, and it has a
        # system token for later system messages. On oMLX,
        # the model followed a later system message in 40 of 40 runs natively, as a `<system>` block and as a sealed one.
        # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md
        re.compile(r'deepseek-v4[.p-]1-flash-1214(?:-|$)'),
        OpenAIModelProfile(
            supports_thinking=True,
            openai_reasoning_efforts=frozenset(('none', 'low', 'high', 'max')),
            openai_chat_supports_max_reasoning_effort=True,
            supports_inline_system_prompts=True,
        ),
    ),
)


def open_weight_model_profile(model_name: str) -> OpenAIModelProfile | None:
    """The profile for an open-weight model under a self-hosted server's name for it, or `None` if it isn't listed.

    A pattern only matches at the start of the name, so a `vendor/model` name never matches: a gateway may remap efforts
    or content parts, so it may not take what the model's own chat template does. A template-rendering server that names
    a model by its repo id, such as vLLM, isn't covered yet. A hosted service that uses bare names and lists one of these
    releases is assumed to follow its template too.
    """
    model_name = model_name.lower()
    for pattern, profile in _OPEN_WEIGHT_PROFILES:
        if pattern.match(model_name):
            return profile
    return None

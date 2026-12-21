from __future__ import annotations

from . import ModelProfile, merge_profile
from ._family import vendor_family_model_profile
from ._special_tokens import special_token_route_profile
from .decision import DecisionModelProfile, decision_model_profile
from .openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile

# Both models' context window, from https://developers.cloudflare.com/workers-ai/models/clairic/ and
# https://developers.cloudflare.com/workers-ai/models/clairic-flash/.
_CLAIRIC_CONTEXT_WINDOW = 65_536
_CLEF_CONTEXT_WINDOWS = {'@cf/cloudflare/clef': 65_536, '@cf/cloudflare/clef-flash': 24_576}


def cloudflare_model_profile(model_name: str) -> ModelProfile | None:
    """Get conservative capabilities for native Workers AI models.

    A chat model gets its family's profile from the `vendor/model` part of its ID, with the input, tool and output
    capabilities Workers AI was verified to serve on top. Unlisted chat models accept text. Override the profile
    explicitly to enable additional capabilities.
    """
    vendor_model_name = model_name.removeprefix('@cf/')
    is_llama_4_scout = model_name == '@cf/meta/llama-4-scout-17b-16e-instruct'
    # `OpenAIJsonSchemaTransformer` is the fallback for the OpenAI-compatible API; a family's own transformer wins.
    return merge_profile(
        OpenAIModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer),
        vendor_family_model_profile(vendor_model_name),
        special_token_route_profile('cloudflare', vendor_model_name),
        OpenAIModelProfile(
            supports_tools=is_llama_4_scout,
            supports_image_input=is_llama_4_scout,
            supports_document_input=False,
            supports_audio_file_input=False,
            supports_video_input=False,
            supports_json_schema_output=is_llama_4_scout,
            supports_json_object_output=False,
            openai_supports_strict_tool_definition=False,
            # Each chunk counts its own tokens, and the last chunk counts the whole response.
            openai_chat_streaming_repeats_usage_totals=True,
        ),
    )


def cloudflare_decisions_model_profile(model_name: str) -> ModelProfile:
    """Get the profile for a Clef [decision model](../models/decision.md) on Workers AI.

    Clef and Clef Flash get their context windows and Cloudflare's question limits. Another Clef ID gets the plain
    decision model profile, never a chat model's.
    """
    profile = decision_model_profile(model_name)
    if (context_window := _CLEF_CONTEXT_WINDOWS.get(model_name)) is None:
        return profile
    return merge_profile(
        profile,
        DecisionModelProfile(
            decision_max_choice_options=255,
            decision_max_score_levels=10,
            context_window=context_window,
        ),
    )


def cloudflare_clairic_model_profile(model_name: str) -> ModelProfile:
    """Get the profile for a [Clairic](https://developers.cloudflare.com/workers-ai/models/clairic/) model on Workers AI.

    Clairic answers one native structured output and takes no tools or free text. Clairic and Clairic Flash both
    have a 65,536-token context window and take PNG, JPEG and WebP images and PDFs.
    """
    return ModelProfile(
        context_window=_CLAIRIC_CONTEXT_WINDOW,
        supports_tools=False,
        supports_text_output=False,
        supports_json_schema_output=True,
        supports_json_object_output=False,
        supports_image_input=True,
        supported_image_media_types=frozenset({'image/png', 'image/jpeg', 'image/webp'}),
        supports_document_input=True,
        supported_document_media_types=frozenset({'application/pdf'}),
        supports_audio_file_input=False,
        supports_video_input=False,
        supports_inline_system_prompts=True,  # state is role/content JSON, so system entries reach the model as written
        default_structured_output_mode='native',
    )

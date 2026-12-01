from __future__ import annotations

from . import ModelProfile, merge_profile
from ._family import vendor_family_model_profile
from ._special_tokens import special_token_route_profile
from .decision import DecisionModelProfile, decision_model_profile
from .openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile

_VERIFIED_TOOL_MODELS = (
    '@cf/meta/llama-4-scout-17b-16e-instruct',
    '@cf/qwen/qwen3-30b-a3b-fp8',
    '@cf/openai/gpt-oss-20b',
    '@cf/openai/gpt-oss-120b',
)


def cloudflare_model_profile(model_name: str) -> ModelProfile | None:
    """Get conservative capabilities for native Workers AI models.

    A chat model gets its family's profile from the `vendor/model` part of its ID, with the input, tool and output
    capabilities Workers AI was verified to serve on top. Unlisted chat models accept text. Override the profile
    explicitly to enable additional capabilities.
    """
    if model_name == '@cf/cloudflare/clef':
        context_window = 65_536
    elif model_name == '@cf/cloudflare/clef-flash':
        context_window = 24_576
    else:
        vendor_model_name = model_name.removeprefix('@cf/')
        # `OpenAIJsonSchemaTransformer` is the fallback for the OpenAI-compatible API; a family's own transformer wins.
        return merge_profile(
            OpenAIModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer),
            vendor_family_model_profile(vendor_model_name),
            special_token_route_profile('cloudflare', vendor_model_name),
            OpenAIModelProfile(
                supports_tools=model_name in _VERIFIED_TOOL_MODELS,
                supports_image_input=model_name == '@cf/meta/llama-4-scout-17b-16e-instruct',
                supports_document_input=False,
                supports_audio_file_input=False,
                supports_video_input=False,
                supports_json_schema_output=model_name == '@cf/meta/llama-4-scout-17b-16e-instruct',
                supports_json_object_output=False,
                openai_supports_strict_tool_definition=False,
            ),
        )
    return merge_profile(
        decision_model_profile(model_name),
        DecisionModelProfile(
            decision_max_choice_options=255,
            decision_max_score_levels=10,
            context_window=context_window,
        ),
    )

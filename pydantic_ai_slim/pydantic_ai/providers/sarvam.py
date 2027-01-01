from __future__ import annotations as _annotations

from typing import Literal, overload

from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._utils import secret_value
from pydantic_ai.profiles import InlineDefsJsonSchemaTransformer, merge_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile
from pydantic_ai.profiles.qwen import qwen_model_profile
from pydantic_ai.providers import missing_api_key_error

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:
    raise ImportError(
        'Please install the `openai` package to use the Sarvam provider, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error
else:
    from ._openai_compatible import (
        AsyncHTTPClient as _OpenAIHTTPClient,
        _OpenAISDKProvider,  # pyright: ignore[reportPrivateUsage]
    )

__all__ = ('SarvamModelName', 'SarvamProvider')

SarvamModelName = Literal[
    'deepseekv4.1-flash-1017',
    'deepseekv4.1-flash-1017-interactive',
    'deepseekv4.1-flash-1214',
    'gemma4',
    'glm5.3',
    'glm5.3-flash',
    'qwen38-27b',
    'sarvam-105b',
    'sarvam-105b-conversations',
]
"""Known Sarvam AI chat models.

See <https://docs.sarvam.ai/api/token-factory/models> for an up to date list of models.
"""

_CONSTRAINED_OUTPUT_DISABLES_THINKING = ModelProfile(
    forced_tool_choice_disables_thinking=True,
    default_structured_output_mode='prompted',
)
"""For models that skip reasoning on a forced tool call or a `response_format` on Sarvam, whatever the effort.

Checked on `sarvam-105b` and `qwen38-27b` on 2026-12-23 with three arithmetic questions, five runs each: Native Output
was right 0 times out of 15 on both, Prompted Output 14 and 15 times. So a structured `output_type` that doesn't pick a
mode is prompted for, and `supports_json_object_output` stays off, as it would constrain Prompted Output too.
"""


_FORCED_TOOL_CHOICE_LOOPS = ModelProfile(supports_forced_tool_choice=False)
"""For models that accept a forced tool choice on Sarvam, but can repeat function tool calls when every step is forced.

Checked on 2026-12-23 with a task that takes seven function tool calls before the output tool. With
`tool_choice='required'`, `gemma4` never finished and `sarvam-105b-conversations` got 15 runs of 26
right. With `'auto'`, both got every run right.
"""


def _sarvam_family_profile(model_name: str) -> ModelProfile | None:
    """What each model on `api.sarvam.ai/v2` accepts, or `None` for a name this provider doesn't know.

    Sarvam's IDs have no `vendor/` prefix and spell the open-weight families its own way (`glm5.3`, `qwen38-27b`), so
    the shared family map can't resolve them. Context windows, image input and, unless noted, `reasoning_effort`
    values are from `GET https://api.sarvam.ai/v2/models`. Efforts and image input were also checked with live requests
    on 2026-12-23.
    """
    if model_name.startswith('sarvam-105b-conversations'):
        # Never reasons: `reasoning_effort` is accepted and ignored.
        return merge_profile(
            ModelProfile(supports_image_input=False, supports_json_object_output=True, context_window=32_000),
            _FORCED_TOOL_CHOICE_LOOPS,
        )
    if model_name.startswith('sarvam-105b'):
        return merge_profile(
            OpenAIModelProfile(
                supports_thinking=True,
                thinking_enabled_by_default=True,
                openai_reasoning_efforts=frozenset(('none', 'low', 'medium', 'high')),
                supports_image_input=False,
                # Responses start with a newline, which would otherwise read as text ahead of a tool call.
                ignore_streamed_leading_whitespace=True,
                context_window=128_000,
            ),
            _CONSTRAINED_OUTPUT_DISABLES_THINKING,
        )
    if model_name.startswith('qwen38'):
        return merge_profile(
            qwen_model_profile(model_name),
            OpenAIModelProfile(
                supports_thinking=True,
                thinking_enabled_by_default=True,
                # `/v2/models` lists only `none`, to turn reasoning off; live requests (2026-12-23) also accept
                # `low`, `medium` and `high` and reason at each level.
                openai_reasoning_efforts=frozenset(('none', 'low', 'medium', 'high')),
                context_window=262_144,
            ),
            _CONSTRAINED_OUTPUT_DISABLES_THINKING,
        )
    if model_name.startswith('glm5.3'):
        return OpenAIModelProfile(
            supports_thinking=True,
            # `none` and `medium` are rejected: "'reasoning_effort' must be one of low, high, max."
            thinking_always_enabled=True,
            thinking_enabled_by_default=True,
            openai_reasoning_efforts=frozenset(('low', 'high', 'max')),
            openai_chat_supports_max_reasoning_effort=True,
            # Every gateway's GLM-5.3 profile inlines `$defs` (`profiles.zai._glm_5_3_schema_profile`,
            # https://github.com/pydantic/pydantic-ai/issues/10243).
            json_schema_transformer=InlineDefsJsonSchemaTransformer,
            supports_json_object_output=True,
            supports_image_input=model_name.startswith('glm5.3-flash'),
            context_window=1_048_576,
        )
    if model_name.startswith('gemma4'):
        return merge_profile(
            OpenAIModelProfile(
                supports_thinking=True,
                # `/v2/models` lists no efforts for it; off by default. `low`/`high`/`max` are documented at
                # https://docs.sarvam.ai/api/token-factory/models/gemma-4-31b and `none`–`max` were checked live (2026-12-23).
                openai_reasoning_efforts=frozenset(('none', 'low', 'high', 'max')),
                openai_chat_supports_max_reasoning_effort=True,
                # Gemma 4 on Sarvam writes a nested object behind a `$ref` as a string, and as an object once inlined.
                json_schema_transformer=InlineDefsJsonSchemaTransformer,
                supports_json_object_output=True,
                context_window=262_144,
            ),
            _FORCED_TOOL_CHOICE_LOOPS,
        )
    if model_name.startswith('deepseekv4.1-flash'):
        return OpenAIModelProfile(
            supports_thinking=True,
            thinking_enabled_by_default=True,
            openai_reasoning_efforts=frozenset(('none', 'low', 'high', 'max')),
            openai_chat_supports_max_reasoning_effort=True,
            supports_json_object_output=True,
            context_window=1_048_576,
        )
    return None


class SarvamProvider(_OpenAISDKProvider):
    """Provider for [Sarvam AI](https://www.sarvam.ai/), which serves its own and open-weight models."""

    credential_env_vars = ('SARVAM_API_KEY',)

    @property
    def name(self) -> str:
        return 'sarvam'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        # `may_tokenize_special_tokens_in_content` stays off: on every model, chat-template tokens in a message were
        # counted as the several tokens of their text, not as one control token (checked live, 2026-12-23).
        return merge_profile(
            OpenAIModelProfile(
                json_schema_transformer=OpenAIJsonSchemaTransformer,
                supports_json_schema_output=True,
                # `GET https://api.sarvam.ai/v2/models` lists only text/image input modalities, and Sarvam rejects
                # PDFs (`type='file'`) and audio on every model listed here (checked live, 2026-12-23). Leaving
                # `supports_document_input` on lets `OpenAIChatModel` keep inlining plain-text documents as text,
                # and `OpenAIChatModel` already disables video input.
                openai_chat_supports_document_input=False,
                supports_audio_file_input=False,
                # A generic setting every model rejects (checked live, 2026-12-23): "`logit_bias` is not supported".
                # `openai_*` settings that a model rejects, such as log probabilities on `glm5.3`, are left for the
                # API to answer.
                openai_unsupported_model_settings=('logit_bias',),
            ),
            _sarvam_family_profile(model_name.lower()),
        )

    @overload
    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None: ...

    @overload
    def __init__(self, *, openai_client: AsyncOpenAI) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None:
        """Create a new Sarvam provider.

        Args:
            api_key: The API key to use for authentication. If not provided, the `SARVAM_API_KEY` environment variable
                will be used if available.
            base_url: The base URL to use for requests. If not provided, `https://api.sarvam.ai/v2` will be used.
            openai_client: An existing `AsyncOpenAI` client to use. If provided, `api_key`, `base_url` and
                `http_client` must be `None`.
            http_client: An existing `httpx2.AsyncClient` or legacy `httpx.AsyncClient` to use for making HTTP requests.
        """
        if openai_client is not None:
            assert api_key is None, 'Cannot provide both `openai_client` and `api_key`'
            assert base_url is None, 'Cannot provide both `openai_client` and `base_url`'
            assert http_client is None, 'Cannot provide both `openai_client` and `http_client`'
            self._client = openai_client
            self._base_url = str(openai_client.base_url)
            return

        api_key = secret_value(api_key) or self.credential_from_env()
        if not api_key:
            raise missing_api_key_error(
                'Set the `SARVAM_API_KEY` environment variable or pass it via `SarvamProvider(api_key=...)` '
                'to use the Sarvam provider.'
            )

        self._base_url = base_url or 'https://api.sarvam.ai/v2'
        self._client = self._create_openai_client(base_url=self._base_url, api_key=api_key, http_client=http_client)

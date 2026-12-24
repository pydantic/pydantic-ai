from __future__ import annotations as _annotations

import re
from typing import overload

from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._utils import secret_value
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile
from pydantic_ai.profiles.qwen import qwen_model_profile

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:
    raise ImportError(
        'Please install the `openai` package to use the Alibaba provider, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error
else:
    from ._openai_compatible import (
        AsyncHTTPClient as _OpenAIHTTPClient,
        _OpenAISDKProvider,  # pyright: ignore[reportPrivateUsage]
    )


# Hybrid models that think by default (https://www.alibabacloud.com/help/en/model-studio/deep-thinking).
# The suffix is `-latest`, a full `YYYY-MM-DD` snapshot, or an `MMDD` snapshot such as `qwen3.8-max-0902`.
_THINKING_ON_BY_DEFAULT_RE = re.compile(r'qwen3\.[5-8]-(plus|flash|max)(-latest|-\d{4}-\d{2}-\d{2}|-\d{4})?')
# Qwen3.7 Max models the deep-thinking page lists as thinking-only, beside the `-thinking` models.
_THINKING_ALWAYS_ON_MODELS = {'qwen3.7-max-preview', 'qwen3.7-max-2026-05-17'}
# Hybrid models that think only when asked. The docs list `qwen-plus` from the `2025-04-28` snapshot on and
# `qwen-flash` from `2025-07-28`; older snapshots can't think.
_THINKING_OFF_BY_DEFAULT_RE = re.compile(r'qwen-(?P<family>plus|flash)(-latest|-(?P<date>\d{4}-\d{2}-\d{2}))?')
_FIRST_THINKING_SNAPSHOT = {'plus': '2025-04-28', 'flash': '2025-07-28'}


def _hybrid_thinking_default(model_name: str) -> bool | None:
    """Whether a hybrid DashScope model thinks by default, or `None` if it isn't a hybrid model."""
    if _THINKING_ON_BY_DEFAULT_RE.fullmatch(model_name):
        return True
    if (match := _THINKING_OFF_BY_DEFAULT_RE.fullmatch(model_name)) and (
        # ISO dates compare in order as strings.
        not (date := match['date']) or date >= _FIRST_THINKING_SNAPSHOT[match['family']]
    ):
        return False
    return None


class AlibabaProvider(_OpenAISDKProvider):
    """Provider for Alibaba Cloud Model Studio (DashScope) OpenAI-compatible API."""

    credential_env_vars = ('ALIBABA_API_KEY', 'DASHSCOPE_API_KEY')

    @property
    def name(self) -> str:
        return 'alibaba'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        base_profile = qwen_model_profile(model_name)

        # Wrap/merge into OpenAIModelProfile.
        # Alibaba's compatible-mode Chat Completions API rejects OpenAI `type:file` content parts,
        # so document input must fail client-side with a clear UserError.
        openai_profile = merge_profile(
            OpenAIModelProfile(
                json_schema_transformer=OpenAIJsonSchemaTransformer,
                openai_chat_supports_document_input=False,
                # DashScope documents no `reasoning.effort` for these models, so unified `thinking` sends no
                # effort on either API; Chat Completions hybrids send `enable_thinking` instead.
                openai_reasoning_efforts=frozenset(),
            ),
            base_profile,
        )

        # DashScope switches thinking with `enable_thinking` in the request body, not `reasoning_effort`.
        # This is set here rather than in `qwen_model_profile`, which other gateways inherit.
        # The wire shape comes from the DashScope docs and hasn't been verified live.
        if '-thinking' in model_name or model_name in _THINKING_ALWAYS_ON_MODELS:
            # Always on, and DashScope's docs say these models don't need `enable_thinking`, so `thinking` sends
            # nothing on either API: the empty effort set resolves every value to no effort, and no on body is set.
            openai_profile = merge_profile(
                openai_profile,
                OpenAIModelProfile(
                    supports_thinking=True,
                    thinking_always_enabled=True,
                    thinking_enabled_by_default=True,
                ),
            )
        elif (on_by_default := _hybrid_thinking_default(model_name)) is not None:
            thinking_profile = OpenAIModelProfile(
                supports_thinking=True,
                thinking_enabled_by_default=on_by_default,
                openai_chat_thinking_on_body={'enable_thinking': True},
                openai_chat_thinking_false_body={'enable_thinking': False},
            )
            if on_by_default is False:
                # DashScope's Chat Completions reference says `tool_choice` `required` isn't supported in thinking mode
                # (https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions). This comes
                # from the docs and hasn't been verified live. The limit is also documented for the models that think by
                # default, which don't set this flag yet: https://github.com/pydantic/pydantic-ai/issues/15925.
                thinking_profile['supports_forced_tool_choice_with_thinking'] = False
            openai_profile = merge_profile(openai_profile, thinking_profile)

        # For Qwen Omni models, force URI audio input encoding
        if 'omni' in model_name.lower():
            openai_profile = merge_profile(openai_profile, OpenAIModelProfile(openai_chat_audio_input_encoding='uri'))

        return openai_profile

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, *, api_key: str | SecretStr, base_url: str | None = None) -> None: ...

    @overload
    def __init__(
        self, *, api_key: str | SecretStr, base_url: str | None = None, http_client: _OpenAIHTTPClient
    ) -> None: ...

    @overload
    def __init__(self, *, openai_client: AsyncOpenAI | None = None) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None:
        api_key = secret_value(api_key)
        if openai_client is not None:
            self._client = openai_client
            self._base_url = str(openai_client.base_url)
        else:
            # NOTE: We support DASHSCOPE_API_KEY for compatibility with Alibaba's official docs.
            api_key = api_key or self.credential_from_env()
            if not api_key:
                raise UserError(
                    'Set the `ALIBABA_API_KEY` environment variable or pass it via '
                    '`AlibabaProvider(api_key=...)` to use the Alibaba provider.'
                )

            self._base_url = base_url or 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1'

            self._client = self._create_openai_client(base_url=self._base_url, api_key=api_key, http_client=http_client)
